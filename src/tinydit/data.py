"""Dataset access for training: bucketed latent memmaps + captions, T5 encoded live.

Layout written by ingest.py (notes/CONTRACTS.md): out/cache/<name>/<bucket>/{lat.npy, rows.jsonl,
val_images.npy} plus meta.json and stats.json. Every batch is one aspect-ratio bucket; buckets are
drawn with P(b) = sum_s w_s P(b|s) and rows inside a batch follow P(s|b), so the global source mix
is exactly the configured weights whatever the per-source bucket shapes are.

Under DDP every rank has its own BucketCache. The bucket is drawn by a generator seeded alike on all
ranks (every rank runs the same shape at a given step); rows, captions and caption drops come from a
generator seeded per rank.
"""
from __future__ import annotations
import json, os, queue, threading, time, zlib
from collections import Counter
import numpy as np, torch
from . import text as T

SOURCE_W = {"pexels": .60, "flux": .25, "coco": .15}       # used when meta.json has no "weights"


class BucketCache:
    """Latents on disk (memmap), captions in RAM, tokenized in the loader thread, T5 live on the GPU."""
    def __init__(self, root, device="cuda", weights=None, models="out/models", long_mode=None):
        meta = json.load(open(os.path.join(root, "meta.json")))
        weights = weights or meta.get("weights") or SOURCE_W
        self.dev = torch.device(device)
        if self.dev.type == "cuda" and self.dev.index is None: self.dev = torch.device("cuda", torch.cuda.current_device())
        self.root, self.buckets = root, meta["buckets"]                            # name -> [W, H]
        self.res = meta.get("res", 256)                                             # side of the square bucket
        self.lat, self.rows, self.train_idx, self.val_idx = {}, {}, {}, {}
        for b in list(self.buckets):
            p = os.path.join(root, b, "rows.jsonl")
            if not os.path.exists(p): continue
            rows = [json.loads(l) for l in open(p)]
            if not rows: continue
            lp = os.path.join(root, b, "lat.npy")                                  # absent where only val rows are used (evalckpt)
            lat = np.load(lp, mmap_mode="r") if os.path.exists(lp) else None
            n = len(rows) if lat is None else min(len(rows), lat.shape[0]); rows = rows[:n]
            self.lat[b], self.rows[b] = lat, rows
            self.train_idx[b] = {s: np.array([i for i, r in enumerate(rows) if r["src"] == s and not r["val"]], dtype=np.int64)
                                 for s in weights}
            self.val_idx[b] = np.array([i for i, r in enumerate(rows) if r["val"]], dtype=np.int64)
        self.names = [b for b in self.buckets if b in self.rows]
        assert self.names, f"no buckets with rows under {root}"
        self.sources = [s for s in weights if any(len(self.train_idx[b][s]) for b in self.names)]
        assert self.sources, f"no training rows under {root} (all rows flagged val?)"
        w = np.array([weights[s] for s in self.sources]); w = w / w.sum()
        cnt = np.array([[len(self.train_idx[b][s]) for b in self.names] for s in self.sources], dtype=np.float64)
        p_b_given_s = cnt / np.maximum(cnt.sum(1, keepdims=True), 1)                  # (S, B)
        self.p_b = (w[:, None] * p_b_given_s).sum(0); self.p_b /= self.p_b.sum()       # (B,)
        self.p_s_given_b = (w[:, None] * p_b_given_s) / np.maximum((w[:, None] * p_b_given_s).sum(0, keepdims=True), 1e-12)
        self.n_train = int(cnt.sum()); self.n_val = int(sum(len(v) for v in self.val_idx.values()))
        self.weights = dict(zip(self.sources, w.tolist()))
        self.has_tok = has_tok = all("long_tok" in self.rows[b][0] for b in self.names)
        self.has_ppl = all("ppl" in self.rows[b][0] for b in self.names)
        self.long_mode = long_mode or ("sentences" if has_tok else "tail")
        assert self.long_mode in ("sentences", "tail") and (self.long_mode == "tail" or has_tok), \
            f"long_mode {self.long_mode!r}: 'sentences' needs rows with long_tok"
        st = json.load(open(os.path.join(root, "stats.json")))
        self.mean = torch.tensor(st["mean"], device=self.dev).view(1, -1, 1, 1).float()
        self.std = torch.tensor(st["std"], device=self.dev).view(1, -1, 1, 1).float()
        self.tok, self.enc = T.load(os.path.join(models, "t5"), self.dev, None if self.dev.type == "cuda" else torch.float32)
        from transformers import AutoTokenizer      # the loader thread's own tokenizer: a fast tokenizer used by two
        self._wtok = AutoTokenizer.from_pretrained(os.path.join(models, "t5"))    # threads at once raises "Already borrowed"
        self._null = T.embed(self.tok, self.enc, [""], T.MAX_SHORT, self.dev)
        print("  cache: " + ", ".join(f"{b} {len(self.rows[b]):,} ({self.buckets[b][0]}x{self.buckets[b][1]}, p={self.p_b[i]:.2f})"
                                     for i, b in enumerate(self.names)), flush=True)
        print(f"  sources {dict(zip(self.sources, [round(float(x), 3) for x in w]))} | train {self.n_train:,} / val {self.n_val:,}"
              f" | long captions: {self.long_mode}", flush=True)
        self.pin = self.dev.type == "cuda"
        self._q: queue.Queue = queue.Queue(maxsize=3); self._thread = None; self.prep_ms = 0.0; self._mix = Counter()

    # ---- CPU side, in the loader thread: pick rows, gather latents, tokenize -------------------
    def _long(self, r, rng, mode=None):
        """One of the row's long captions. 'sentences': whole sentences that fit 128 tokens (text.pick_sentences);
        'tail': the caption as it is, cut by the tokenizer at 128 tokens."""
        k = int(rng.integers(len(r["long"])))
        if (mode or self.long_mode) == "sentences":
            sents = T.split_sentences(r["long"][k])
            if len(sents) == len(r["long_tok"][k]): return T.pick_sentences(sents, r["long_tok"][k], rng)
        return r["long"][k]

    def _pick(self, bs, cfg_drop, p_long, rb, rr):
        """rb draws the bucket (seeded alike on all ranks), rr the rows, captions and drops (seeded per rank)."""
        bi = rb.choice(len(self.names), p=self.p_b); b = self.names[bi]
        src = rr.choice(len(self.sources), size=bs, p=self.p_s_given_b[:, bi])
        idx = np.sort(np.array([rr.choice(self.train_idx[b][self.sources[s]]) for s in src]))   # sorted reads are friendlier
        z = torch.from_numpy(np.ascontiguousarray(self.lat[b][idx]))
        texts, is_long, mix = [], [], Counter({"bucket:" + b: bs})                 # mix: what the batch is made of
        for i in idx:
            r = self.rows[b][int(i)]; u = rr.random()
            mix["src:" + r["src"]] += 1; mix["ppl"] += bool(r.get("ppl"))
            if u < cfg_drop: texts.append(""); is_long.append(False); mix["mode:empty"] += 1
            elif u < cfg_drop + p_long: texts.append(self._long(r, rr)); is_long.append(True); mix["mode:long"] += 1
            else: texts.append(rr.choice(r["short"])); is_long.append(False); mix["mode:short"] += 1
        toks = T.tokenize_mixed(self._wtok, texts, is_long)
        mix["tok"] = sum(int(am.sum()) - len(ix) for ix, _, am in toks); mix["n"] = bs   # caption tokens without EOS
        if self.pin: z, toks = z.pin_memory(), [tuple(x.pin_memory() for x in p) for p in toks]
        return bi, z, toks, mix

    def _worker(self, bs, cfg_drop, p_long, rb, rr, slow_ms):
        if self.pin: torch.cuda.set_device(self.dev)          # pinning from this thread must not open a context on GPU 0
        try:
            while True:
                t = time.perf_counter()
                item = self._pick(bs, cfg_drop, p_long, rb, rr)
                if slow_ms: time.sleep(slow_ms / 1e3)            # --drill slow-data
                self.prep_ms = (time.perf_counter() - t) * 1e3
                self._q.put(item)
        except BaseException as ex:                              # hand it to the training thread rather than hang it
            self._q.put(ex); raise

    def start(self, bs, cfg_drop, p_long, bucket_seed, row_seed, slow_ms=0):
        rb, rr = np.random.default_rng(bucket_seed), np.random.default_rng(row_seed)
        self._thread = threading.Thread(target=self._worker, args=(bs, cfg_drop, p_long, rb, rr, slow_ms), daemon=True)
        self._thread.start()

    # ---- GPU side ------------------------------------------------------------------------------
    def get(self):
        """The loader thread's next batch: (bucket, whitened latents on the GPU, token ids for encode())."""
        item = self._q.get()
        if isinstance(item, BaseException): raise RuntimeError("data loader thread failed") from item
        bi, z, toks, mix = item
        self._mix.update(mix)
        z = (z.to(self.dev, non_blocking=True).float() - self.mean) / self.std
        return self.names[bi], z, toks

    def take_mix(self):
        """The composition of the batches taken since the last call: shares by source, bucket and caption mode,
        mean tokens of a non-empty caption, share of people rows (when rows carry the flag)."""
        m, self._mix = self._mix, Counter()
        n = max(m["n"], 1); share = lambda k: {x.split(":", 1)[1]: round(v / n, 4) for x, v in sorted(m.items()) if x.startswith(k + ":")}
        out = {"src": share("src"), "bucket": share("bucket"), "mode": share("mode"),
               "tok": round(m["tok"] / max(n - m["mode:empty"], 1), 1)}
        if self.has_ppl: out["ppl"] = round(m["ppl"] / n, 4)
        return out

    def encode(self, toks, n):
        return T.encode_parts(self.enc, toks, n, T.MAX_LONG, self.dev)    # fixed width: one compiled graph per bucket

    def batch(self):
        b, z, toks = self.get()
        return (b, z, *self.encode(toks, z.shape[0]))

    def _encode(self, texts, is_long):
        return self.encode(T.tokenize_mixed(self.tok, texts, is_long), len(texts))

    def fixed_val(self, n=1000, seed=0):
        """The fixed-input validation set: about n held-out rows whose caption, noise and timestep are functions of
        the cache alone, so every run and every step scores identical inputs. The rows come from one fixed shuffle;
        the k-th gets t = (k + 0.5) / n (stratified uniformly over [0, 1], not the training distribution), and its
        caption and noise seed come from a hash of (source, id). -> [{b, i, id, src, ppl, long, cap, seed, t}]"""
        allv = [(b, int(i)) for b in sorted(self.names) for i in self.val_idx[b]]
        pick = np.random.default_rng(seed).permutation(len(allv))[:n]
        mode = "sentences" if self.has_tok else "tail"                       # the same captions whatever --long-mode
        out = []
        for k, j in enumerate(pick):
            b, i = allv[j]; r = self.rows[b][i]
            h = zlib.crc32(f"{r['src']}/{r.get('id', i)}".encode()); rr = np.random.default_rng(h); lg = bool(rr.random() < 0.5)
            out.append({"b": b, "i": i, "id": r.get("id", i), "src": r["src"], "ppl": r.get("ppl"), "long": lg, "seed": h, "t": (k + 0.5) / len(pick),
                        "cap": self._long(r, rr, mode) if lg else str(rr.choice(r["short"]))})
        return out

    def fixed_val_batches(self, items, bs=None):
        """fixed_val items in batches of one bucket: (items, z, e, t, ctx, msk) on the device.
        Default batch: 128 at 256 px, scaled down with the token count."""
        bs = bs or max(8, 128 * 256 ** 2 // self.res ** 2)
        by = {}
        for it in items: by.setdefault(it["b"], []).append(it)
        for b in sorted(by):
            its = sorted(by[b], key=lambda x: x["i"])
            for k in range(0, len(its), bs):
                ch = its[k:k + bs]
                z = torch.from_numpy(np.ascontiguousarray(self.lat[b][[x["i"] for x in ch]])).to(self.dev).float()
                z = (z - self.mean) / self.std
                e = torch.stack([torch.randn(z.shape[1:], generator=torch.Generator().manual_seed(x["seed"])) for x in ch]).to(self.dev)
                t = torch.tensor([x["t"] for x in ch], device=self.dev)
                ctx, msk = self._encode([x["cap"] for x in ch], [x["long"] for x in ch])
                yield ch, z, e, t, ctx, msk

    def val_prompts(self, n_per_bucket, rng_seed=7):
        """Held-out captions for eval grids/metrics: [(bucket, caption, ref_image_index)]."""
        rng = np.random.default_rng(rng_seed); out = []
        for b in self.names:
            vi = self.val_idx[b]
            if len(vi) == 0: continue
            take = rng.choice(len(vi), size=min(n_per_bucket, len(vi)), replace=False)
            for j in sorted(take):
                r = self.rows[b][int(vi[j])]
                out.append((b, self._long(r, rng) if rng.random() < 0.5 else rng.choice(r["short"]), int(j)))
        return out

    def val_images(self, b):
        p = os.path.join(self.root, b, "val_images.npy")
        return np.load(p, mmap_mode="r") if os.path.exists(p) else None

    def null(self):
        return self._null[0].float(), self._null[1]

    def text_for(self, texts):
        """Prompts for sampling, each up to 128 tokens (a caption shorter than that encodes the same either way)."""
        return self._encode(texts, [bool(t) for t in texts])
