"""Bucketed, streaming ingest for run 1 (see notes/CONTRACTS.md for the binding layout).

Three sources, one process each, each writing its OWN sub-cache so they can run concurrently
without locks; `merge` then concatenates the sub-caches into the final layout:

    out/cache/<name>/src_<source>/<bucket>/{lat.npy, rows.jsonl, val_images.npy}
    out/cache/<name>/src_<source>/progress.json
        --merge-->
    out/cache/<name>/<bucket>/{lat.npy, rows.jsonl, val_images.npy}
    out/cache/<name>/{meta.json, stats.json}

Every source streams: download -> decode -> bucket -> FLUX.2 AE encode -> append fp16 latent
row + one JSON line -> delete the raw shard. Images are never kept. A run is resumable: the
number of valid rows per bucket is the line count of rows.jsonl, and progress.json remembers
where each source stopped. Bucket assignment is seeded by the sample id, so a resumed run
makes the same choices.

    python -m tinydit.ingest coco   --cache out/cache/run1
    python -m tinydit.ingest pexels --cache out/cache/run1
    python -m tinydit.ingest pexels2 --cache out/cache/run1
    python -m tinydit.ingest flux   --cache out/cache/run1 --target 1200000
    python -m tinydit.ingest merge  --cache out/cache/run1 [--remove-src]
    python -m tinydit.ingest merge  --cache out/cache/run1 --append src_pexels2   # add a source later; stats.json untouched
    python -m tinydit.ingest check  --cache out/cache/run1

coco   train2017 (zip if complete, else image URLs), human captions = short, GPT-4V = long
pexels bghira/photo-concept-bucket via the Pexels CDN at 640 px wide, CogVLM = short,
       zlab-princeton/i1-captions (Qwen3-VL) joined by Pexels id = long
pexels2 animetimm/pexels-tagger-v0-w640-ws-full (gated, 127 WebDataset tars, 640 px wide), the
       ids NOT in photo-concept-bucket; long = i1 Qwen3-VL captions, short = their first sentence;
       rows without an i1 caption are skipped; src is "pexels" so both sets share one weight
flux   LucasFang/FLUX-Reason-6M Aesthetics parts, clarity>=9 & structure>=9,
       caption_detail = long (caption_entity if cropped >20%), caption_entity = short

--res 512 (the 512 px stage) runs every source through one streaming pipeline (`run_source`, below the
256 px code): shards split across processes with --part i/n, decode and resize in a process pool, the
AE on --device, a checkpoint after every chunk. Sources at 512:

pexels     animetimm/pexels-tagger-v0-w640-ws-full tars only (never the Pexels CDN); long = i1 caption1,
           short = CogVLM (photo-concept-bucket metadata) or the first sentence of caption1; people-first
megalith   moondream/megalith-mdqa parquet; long = i1 megalith10m caption1 (key zero-padded to 9 digits),
           short = Moondream caption; random rows
ccby       data-archetype/commoncatalog_cc_by_3m_1024 tars; long = its caption, short = its first
           sentence; id = the tar key (joins back to the photo and its author); people-first
openimages Fhrozen/openimages-narratives-v2 parquet; long = Qwen3-VL caption, short = its first sentence;
           no engravings, drawings, illustrations or paintings; people-first
coco       train2017 images with licence id 4, 5 or 7 (BY, BY-SA, no known restrictions), by URL
flux       FLUX-Reason-6M Aesthetics, clarity>=9 & structure>=9, captions that mention no person

    python -m tinydit.ingest pexels --res 512 --cache C --part 0/8 --device cuda:0 --shards-dir S/pexels
    python -m tinydit.ingest merge  --res 512 --cache C --stats tinydit256/stats.json --remove-src
    python -m tinydit.ingest check  --res 512 --cache C
scripts/ingest512.sh runs all of it across the GPUs of one machine.
"""
from __future__ import annotations
import hashlib, io, json, math, os, queue, random, re, shlex, shutil, signal, subprocess, sys, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np

BUCKETS = {"1_1": (256, 256), "4_3": (288, 224), "3_4": (224, 288), "3_2": (320, 208), "2_3": (208, 320)}
RES_BUCKETS = {256: BUCKETS, 512: {k: (2 * w, 2 * h) for k, (w, h) in BUCKETS.items()}}
SOURCES = ("coco", "pexels", "pexels2", "flux")
SOURCES_V2 = ("pexels", "megalith", "ccby", "openimages", "coco", "flux")
AE_NAME, LATENT_CH, F = "flux2", 32, 8
VAL_PER_SOURCE = 1000
VAL_PER_RES = {256: 1000, 512: 500}
TARGETS_512 = {"pexels": 370_000, "megalith": 180_000, "ccby": 180_000, "openimages": 90_000, "coco": 30_000, "flux": 150_000}
WEIGHTS_512 = {k: round(v / sum(TARGETS_512.values()), 4) for k, v in TARGETS_512.items()}
PEOPLE_SHARE = 0.70          # people-first sources: people and other images taken 70:30
MAX_UPSCALE = 1.08           # an image may be enlarged at most this much to cover its bucket
MAX_CROP = 0.36              # a bucket an image qualifies for removes at most this share of its long side
HF = "https://huggingface.co"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) tinydit-ingest/0.1"}
# extra curl options for every download, e.g. TINYDIT_CURL_OPTS="-4" where IPv6 is broken; "-4" also makes
# Python's own sockets (COCO image fetches) use IPv4
CURL_OPTS = shlex.split(os.environ.get("TINYDIT_CURL_OPTS", ""))
if "-4" in CURL_OPTS or "--ipv4" in CURL_OPTS:
    import socket as _socket
    _gai = _socket.getaddrinfo
    def _gai_v4(*a, **k):
        r = [x for x in _gai(*a, **k) if x[0] == _socket.AF_INET]
        return r or _gai(*a, **k)
    _socket.getaddrinfo = _gai_v4


def _log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def _token():
    for p in ("/root/volume/.tinydit_token", "/home/ivan/volume/.tinydit_token"):
        if os.path.exists(p):
            for line in open(p):
                if line.startswith("HF_TOKEN="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return os.environ.get("HF_TOKEN")


def _curl(url, out, token=None, quiet=True):
    """Resumable download with curl; returns path. Skips if the file is already complete
    (curl -C - exits 0 immediately when the server says the range is satisfied)."""
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cmd = ["curl", "-sL", "--fail", "--retry", "5", "-C", "-", "-o", out]
    if token: cmd += ["-H", f"Authorization: Bearer {token}"]
    r = subprocess.run(cmd + [url])
    if r.returncode not in (0, 33):        # 33 = range not satisfiable = already complete
        raise RuntimeError(f"curl failed ({r.returncode}) for {url}")
    return out


# ------------------------------------------------------------------ bucketing -----------
def _crop_frac(ar, bucket):
    bw, bh = BUCKETS[bucket]; bar = bw / bh          # every resolution has the same five aspect ratios
    return 1 - min(ar, bar) / max(ar, bar)


def assign_bucket(w, h, real: bool, seed: str):
    """-> (bucket or None, crop fraction). Rules from CONTRACTS.md."""
    ar = w / h
    if ar > 2.0 or ar < 0.5:
        return None, 1.0
    rng = random.Random(hashlib.md5(seed.encode()).hexdigest())
    if real:
        b = min(BUCKETS, key=lambda k: _crop_frac(ar, k))
        if _crop_frac(ar, "1_1") <= 0.30 and rng.random() < 0.5:
            b = "1_1"
    else:
        b = "1_1" if rng.random() < 0.45 else rng.choice(["4_3", "3_4", "3_2", "2_3"])
    return b, _crop_frac(ar, b)


def fit_to_bucket(im, bucket):
    """PIL image -> uint8 (3, H, W) array covering the bucket, centre-cropped, LANCZOS."""
    from PIL import Image
    bw, bh = BUCKETS[bucket]
    W, H = im.size
    if getattr(im, "format", None) == "JPEG":
        im.draft("RGB", (bw * 2, bh * 2))          # cheap JPEG DCT downscale first
        W2, H2 = im.size
    im = im.convert("RGB")
    W, H = im.size
    s = max(bw / W, bh / H)
    nw, nh = max(bw, round(W * s)), max(bh, round(H * s))
    im = im.resize((nw, nh), Image.LANCZOS, reducing_gap=3.0)
    l, t = (nw - bw) // 2, (nh - bh) // 2
    im = im.crop((l, t, l + bw, t + bh))
    return np.asarray(im).transpose(2, 0, 1)


def first_sentence(s: str) -> str:
    s = (s or "").strip()
    for sep in (". ", "! ", "? ", ".\n"):
        i = s.find(sep)
        if 0 < i < len(s) - 1:
            return s[:i + 1].strip()
    return s


# ------------------------------------------------------------------ writer --------------
class SubCache:
    """Per-source sub-cache: one memmap + jsonl + val_images per bucket, append-only.

    truncate=True (the 512 px pipeline): on open, every rows.jsonl is cut back to the row count saved in
    progress.json at the last checkpoint, so rows written after it (an interrupted chunk) are redone once
    instead of duplicated."""
    def __init__(self, root, source, capacity, buckets=None, val_cap=None, truncate=False):
        self.root, self.source = root, source
        self.buckets = buckets or BUCKETS
        val_cap = VAL_PER_SOURCE if val_cap is None else val_cap
        self.dir = os.path.join(root, f"src_{source}"); os.makedirs(self.dir, exist_ok=True)
        self.prog_p = os.path.join(self.dir, "progress.json")
        self.prog = json.load(open(self.prog_p)) if os.path.exists(self.prog_p) else {}
        self.lat, self.val_img, self.rows_f, self.n, self.n_val_b = {}, {}, {}, {}, {}
        for b, (bw, bh) in self.buckets.items():
            d = os.path.join(self.dir, b); os.makedirs(d, exist_ok=True)
            lp, vp, rp = os.path.join(d, "lat.npy"), os.path.join(d, "val_images.npy"), os.path.join(d, "rows.jsonl")
            shape = (capacity, LATENT_CH, bh // F, bw // F)
            if os.path.exists(lp):
                self.lat[b] = np.load(lp, mmap_mode="r+")
                if self.lat[b].shape[0] < capacity:
                    raise RuntimeError(f"{lp} capacity {self.lat[b].shape[0]} < requested {capacity}")
            else:
                self.lat[b] = np.lib.format.open_memmap(lp, mode="w+", dtype=np.float16, shape=shape)
            if os.path.exists(vp):
                self.val_img[b] = np.load(vp, mmap_mode="r+")
            else:
                self.val_img[b] = np.lib.format.open_memmap(vp, mode="w+", dtype=np.uint8,
                                                            shape=(max(1, val_cap), 3, bh, bw))
            if truncate and os.path.exists(rp):
                keep = int(self.prog.get("rows", {}).get(b, 0))
                lines = [l for l in open(rp) if l.strip()]
                if len(lines) != keep:
                    with open(rp + ".tmp", "w") as fo:
                        fo.writelines(lines[:keep])
                    os.replace(rp + ".tmp", rp)
            n = 0; nv = 0
            if os.path.exists(rp):
                for line in open(rp):
                    if line.strip():
                        n += 1
                        if '"val": true' in line: nv += 1
            self.n[b], self.n_val_b[b] = n, nv
            self.rows_f[b] = open(rp, "a")
        self.total = sum(self.n.values()); self.n_val = sum(self.n_val_b.values())

    def append(self, bucket, z_fp16, rows, imgs):
        """z_fp16: (k, C, h, w) np.float16; rows: list of dicts (with 'val'); imgs: list of uint8 (3,H,W)"""
        k = len(rows); i0 = self.n[bucket]
        if i0 + k > self.lat[bucket].shape[0]:
            raise RuntimeError(f"bucket {bucket} full ({self.lat[bucket].shape[0]} rows); raise --capacity")
        self.lat[bucket][i0:i0 + k] = z_fp16
        for r, im in zip(rows, imgs):
            if r["val"]:
                j = self.n_val_b[bucket]
                if j < self.val_img[bucket].shape[0]:
                    self.val_img[bucket][j] = im
                self.n_val_b[bucket] += 1
            self.rows_f[bucket].write(json.dumps(r, ensure_ascii=False) + "\n")
        self.rows_f[bucket].flush()
        self.n[bucket] += k; self.total += k
        self.n_val = sum(self.n_val_b.values())

    def save_progress(self, **kw):
        self.prog.update(kw); self.prog["rows"] = self.n; self.prog["total"] = self.total
        json.dump(self.prog, open(self.prog_p + ".tmp", "w"), indent=1)
        os.replace(self.prog_p + ".tmp", self.prog_p)

    def flush(self):
        for b in self.buckets:
            self.lat[b].flush(); self.val_img[b].flush(); self.rows_f[b].flush()


class Encoder:
    """Batches decoded images per bucket and pushes them through the frozen FLUX.2 AE."""
    def __init__(self, cache: SubCache, batch=64, models="out/models", device="cuda", dtype="fp32"):
        """dtype fp32: fp32 weights under bf16 autocast (the 256 px run's latents); bf16: bf16 weights, ~1.9x
        faster on the FLUX.2 AE at 512 px, latents differ by ~0.9% rms (group norms in bf16)."""
        import torch
        from . import ae as AE
        self.torch, self.AE, self.cache, self.batch, self.dev = torch, AE, cache, batch, device
        self.dtype = torch.bfloat16 if dtype == "bf16" else torch.float32
        AE.fetch(AE_NAME, models)
        self.ae = AE.load(AE_NAME, os.path.join(models, AE_NAME), device=device, dtype=self.dtype)
        self.pending = {b: [] for b in cache.buckets}
        self.written = 0; self.gpu_s = 0.0; self.gpu_n = 0

    def add(self, bucket, img, row):
        self.pending[bucket].append((img, row))
        if len(self.pending[bucket]) >= self.batch:
            self._encode(bucket)

    def n_pending(self):
        return sum(len(v) for v in self.pending.values())

    def _encode(self, bucket):
        items = self.pending[bucket]; self.pending[bucket] = []
        if not items: return
        imgs = [it[0] for it in items]; rows = [it[1] for it in items]
        t0 = time.perf_counter()
        x = (self.torch.from_numpy(np.stack(imgs)).to(self.dev, non_blocking=True).float() / 127.5 - 1.0).to(self.dtype)
        with self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            z = self.AE.encode(self.ae, x)
        z = z.float().cpu().numpy().astype(np.float16)
        self.gpu_s += time.perf_counter() - t0; self.gpu_n += len(items)
        self.cache.append(bucket, z, rows, imgs)
        self.written += len(items)

    def flush(self):
        for b in self.cache.buckets: self._encode(b)
        self.cache.flush()


class Progress:
    def __init__(self, name, total=None, every=500):
        self.name, self.total, self.every = name, total, every
        self.t0 = time.time(); self.ok = 0; self.fail = 0; self.drop = 0; self.last = 0

    def tick(self, ok=0, fail=0, drop=0, force=False):
        self.ok += ok; self.fail += fail; self.drop += drop
        if force or self.ok - self.last >= self.every:
            self.last = self.ok; dt = time.time() - self.t0
            tot = f"/{self.total:,}" if self.total else ""
            _log(f"[{self.name}] rows {self.ok:,}{tot}  {self.ok/max(dt,1e-6):.1f} rows/s  "
                 f"fails {self.fail}  dropped(aspect) {self.drop}  elapsed {dt/60:.1f} min")


def _row(src, id_, long_caps, short_caps, crop, w, h, val):
    long_caps = [c.strip() for c in long_caps if c and c.strip()]
    short_caps = [c.strip() for c in short_caps if c and c.strip()]
    if not short_caps: short_caps = [first_sentence(long_caps[0])] if long_caps else []
    if not long_caps: long_caps = list(short_caps)
    if not long_caps: return None
    return {"src": src, "id": str(id_), "long": long_caps, "short": short_caps,
            "crop": round(float(crop), 4), "w": int(w), "h": int(h), "val": bool(val)}


def _fetch(url, timeout=20, retries=3):
    import requests
    for a in range(retries):
        try:
            r = requests.get(url, headers=UA, timeout=timeout)
            if r.status_code == 200 and r.content: return r.content
            if r.status_code in (403, 404, 410): return None
        except Exception:
            pass
        time.sleep(1.5 * (a + 1))
    return None


# ------------------------------------------------------------------ coco ----------------
def ingest_coco(cache_root, limit=0, capacity=130_000, workers=24, batch=64):
    from PIL import Image
    raw = os.path.join("out", "cache", "coco", "raw"); os.makedirs(raw, exist_ok=True)
    ann_zip = _curl("http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
                    os.path.join(raw, "annotations.zip"))
    ann = json.loads(zipfile.ZipFile(ann_zip).read("annotations/captions_train2017.json"))
    caps = {}
    for a in ann["annotations"]: caps.setdefault(a["image_id"], []).append(a["caption"].strip())
    images = sorted([im for im in ann["images"] if im["id"] in caps], key=lambda x: x["id"])
    # GPT-4V long captions (LVIS split of COCO), joined by image id parsed from the url
    gpt_p = _curl(f"{HF}/datasets/laion/220k-GPT4Vision-captions-from-LIVIS/resolve/main/lvis_caption_url.parquet",
                  os.path.join(raw, "lvis_caption_url.parquet"), _token())
    import pyarrow.parquet as pq
    t = pq.read_table(gpt_p, columns=["url", "caption"]).to_pydict()
    gpt = {}
    for u, c in zip(t["url"], t["caption"]):
        if "/train2017/" in u:
            try: gpt.setdefault(int(u.rsplit("/", 1)[1].split(".")[0]), []).append(c.strip())
            except ValueError: pass
    _log(f"[coco] {len(images):,} images, {sum(len(v) for v in caps.values()):,} human captions, "
         f"GPT-4V captions for {sum(1 for im in images if im['id'] in gpt):,} of them")

    zpath = os.path.join(raw, "train2017.zip"); zf = None
    try:
        zf = zipfile.ZipFile(zpath); zf.getinfo("train2017/000000000009.jpg")
        _log("[coco] reading images from train2017.zip")
    except Exception:
        zf = None; _log("[coco] train2017.zip not complete; fetching images by URL (slower)")
    zlock = threading.Lock()

    cache = SubCache(cache_root, "coco", capacity); enc = Encoder(cache, batch)
    start = cache.prog.get("next", 0)
    if limit: images = images[:limit]
    prog = Progress("coco", len(images)); prog.ok = start; prog.last = start
    _log(f"[coco] resuming at image index {start} (rows so far {cache.total:,})")

    def work(im):
        try:
            if zf is not None:
                with zlock: b = zf.read("train2017/" + im["file_name"])
            else:
                b = _fetch("http://images.cocodataset.org/train2017/" + im["file_name"])
                if b is None: return im, None, "fetch"
            bucket, crop = assign_bucket(im["width"], im["height"], True, f"coco{im['id']}")
            if bucket is None: return im, None, "aspect"
            pil = Image.open(io.BytesIO(b))
            return im, (bucket, crop, fit_to_bucket(pil, bucket)), None
        except Exception as ex:
            return im, None, f"{type(ex).__name__}"

    CH = 512
    with ThreadPoolExecutor(workers) as ex:
        for c0 in range(start, len(images), CH):
            chunk = images[c0:c0 + CH]
            for im, res, err in ex.map(work, chunk):
                if res is None:
                    prog.tick(fail=err != "aspect", drop=err == "aspect"); continue
                bucket, crop, arr = res
                val = cache.total + sum(len(v) for v in enc.pending.values()) < VAL_PER_SOURCE
                row = _row("coco", im["id"], gpt.get(im["id"], []), caps[im["id"]][:5], crop,
                           im["width"], im["height"], val)
                if row is None: prog.tick(fail=1); continue
                enc.add(bucket, arr, row); prog.tick(ok=1)
            enc.flush(); cache.save_progress(next=c0 + CH)
    enc.flush(); cache.save_progress(next=len(images), done=True); prog.tick(force=True)
    _log(f"[coco] done: {cache.total:,} rows " + str(cache.n))


# ------------------------------------------------------------------ pexels --------------
def _load_i1_pexels(raw, need_ids: set, keep=3):
    """Qwen3-VL captions for the Pexels ids we will use. Streams the 3 parquet files
    (4.3 GB) row-group by row-group, keeping only matching keys."""
    import pyarrow.parquet as pq
    tok = _token(); out = {}
    for i in (1, 2, 3):
        p = _curl(f"{HF}/datasets/zlab-princeton/i1-captions/resolve/main/pexels/train-0000{i}.parquet",
                  os.path.join(raw, f"i1_pexels_train-0000{i}.parquet"), tok)
        pf = pq.ParquetFile(p)
        cols = [c for c in pf.schema_arrow.names if c.startswith("caption")][:keep]
        for rg in range(pf.num_row_groups):
            tb = pf.read_row_group(rg, columns=["key", *cols]).to_pydict()
            for j, k in enumerate(tb["key"]):
                if k in need_ids:
                    out[k] = [tb[c][j] for c in cols if tb[c][j]]
        _log(f"[pexels] i1 captions file {i}: matched {len(out):,} of {len(need_ids):,} ids so far")
    return out


def ingest_pexels(cache_root, limit=0, capacity=600_000, workers=32, batch=64, res=256):
    """The Pexels CDN source of the 256 px run. Pexels' terms forbid automatic collection from the site for
    machine learning, so it does not run for anything new: at 512 px `pexels` reads the HF tar copy."""
    if res != 256:
        raise SystemExit("the Pexels CDN source runs only at --res 256; at 512 `pexels` reads the HF tars")
    from PIL import Image
    import pyarrow.parquet as pq
    raw = os.path.join("out", "cache", "pexels", "raw"); os.makedirs(raw, exist_ok=True)
    p = _curl(f"{HF}/datasets/bghira/photo-concept-bucket/resolve/main/photo-concept-bucket.parquet",
              os.path.join(raw, "photo-concept-bucket.parquet"), _token())
    t = pq.read_table(p, columns=["id", "url", "width", "height", "cogvlm_caption"]).to_pydict()
    rows = list(zip(t["id"], t["url"], t["width"], t["height"], t["cogvlm_caption"]))
    if limit: rows = rows[:limit]
    long_caps = _load_i1_pexels(raw, {str(r[0]) for r in rows})
    _log(f"[pexels] {len(rows):,} rows; Qwen3-VL long captions for {len(long_caps):,} ({100*len(long_caps)/max(1,len(rows)):.1f}%)")

    cache = SubCache(cache_root, "pexels", capacity); enc = Encoder(cache, batch)
    start = cache.prog.get("next", 0)
    prog = Progress("pexels", len(rows)); prog.ok = start; prog.last = start
    _log(f"[pexels] resuming at row {start} (rows so far {cache.total:,})")

    def work(r):
        pid, url, w, h, cap = r
        try:
            bucket, crop = assign_bucket(w, h, True, f"pexels{pid}")
            if bucket is None: return r, None, "aspect"
            b = _fetch(url.split("?")[0] + "?auto=compress&cs=tinysrgb&w=640")
            if b is None: return r, None, "fetch"
            pil = Image.open(io.BytesIO(b))
            return r, (bucket, crop, fit_to_bucket(pil, bucket)), None
        except Exception as ex:
            return r, None, type(ex).__name__

    CH = 1024
    with ThreadPoolExecutor(workers) as ex:
        for c0 in range(start, len(rows), CH):
            for r, res, err in ex.map(work, rows[c0:c0 + CH]):
                if res is None:
                    prog.tick(fail=err != "aspect", drop=err == "aspect"); continue
                bucket, crop, arr = res
                pid, url, w, h, cap = r
                val = cache.total + sum(len(v) for v in enc.pending.values()) < VAL_PER_SOURCE
                row = _row("pexels", pid, long_caps.get(str(pid), []), [cap], crop, w, h, val)
                if row is None: prog.tick(fail=1); continue
                enc.add(bucket, arr, row); prog.tick(ok=1)
            enc.flush(); cache.save_progress(next=c0 + CH)
    enc.flush(); cache.save_progress(next=len(rows), done=True); prog.tick(force=True)
    _log(f"[pexels] done: {cache.total:,} rows " + str(cache.n))


# ------------------------------------------------------------------ pexels2 -------------
PEXELS2_REPO = "animetimm/pexels-tagger-v0-w640-ws-full"


def _pexels2_shards():
    import requests
    h = dict(UA); tok = _token()
    if tok: h["Authorization"] = f"Bearer {tok}"
    r = requests.get(f"{HF}/api/datasets/{PEXELS2_REPO}/tree/main", headers=h, timeout=60,
                     params={"recursive": "true"}); r.raise_for_status()
    tars = sorted(x["path"] for x in r.json() if x["path"].endswith(".tar"))
    order = {"train": 0, "val": 1, "test": 2}
    return sorted(tars, key=lambda p: (order.get(p.split("/")[0], 9), p))


def _iter_tar_pairs(path):
    """Stream a WebDataset tar: yield (key, webp_bytes, json_dict) for each complete pair."""
    import tarfile
    buf = {}
    with tarfile.open(path, mode="r|") as tf:
        for m in tf:
            if not m.isfile(): continue
            base, _, ext = os.path.basename(m.name).rpartition(".")
            data = tf.extractfile(m).read()
            d = buf.setdefault(base, {}); d[ext.lower()] = data
            if "webp" in d and "json" in d:
                buf.pop(base)
                try: meta = json.loads(d["json"])
                except Exception: continue
                yield base, d["webp"], meta


def ingest_pexels2(cache_root, limit=0, capacity=2_300_000, workers=24, batch=64, prefetch=2):
    """The gated 2.8M-image Pexels pool (640 px wide, aspect kept), minus the ids already covered
    by the CDN `pexels` source. Captions come only from the i1 Qwen3-VL join; rows without one are
    skipped. Rows carry src="pexels" so training weights treat both Pexels sets as one source."""
    from PIL import Image
    import pyarrow.parquet as pq
    raw = os.path.join("out", "cache", "pexels2", "raw"); os.makedirs(raw, exist_ok=True)
    tmp = os.path.join("out", "cache", "pexels2", "_tar"); os.makedirs(tmp, exist_ok=True)
    tok = _token()
    # ids already ingested through the CDN list -> skip here
    pcb = _curl(f"{HF}/datasets/bghira/photo-concept-bucket/resolve/main/photo-concept-bucket.parquet",
                os.path.join("out", "cache", "pexels", "raw", "photo-concept-bucket.parquet"), tok)
    skip = {str(i) for i in pq.read_table(pcb, columns=["id"]).column("id").to_pylist()}
    meta = json.load(open(_curl(f"{HF}/datasets/{PEXELS2_REPO}/resolve/main/meta.json",
                                os.path.join(raw, "meta.json"), tok)))
    all_ids = {str(i) for i in meta["exist_ids"]}
    need = all_ids - skip
    _log(f"[pexels2] {len(all_ids):,} ids in the repo, {len(all_ids & skip):,} already covered by the CDN set, "
         f"{len(need):,} to ingest")
    shards = _pexels2_shards()
    _log(f"[pexels2] {len(shards)} tar shards")

    cache = SubCache(cache_root, "pexels2", capacity); enc = Encoder(cache, batch)
    done = set(cache.prog.get("done_shards", []))
    want_rows = limit or len(need)
    prog = Progress("pexels2", want_rows if limit else None); prog.ok = cache.total; prog.last = cache.total
    stats = cache.prog.get("stats", {"skip_cdn": 0, "no_caption": 0})

    q: queue.Queue = queue.Queue(maxsize=prefetch)
    stop = threading.Event()
    def producer():
        for i, rel in enumerate(shards):
            if stop.is_set(): break
            if i in done: continue
            local = os.path.join(tmp, rel.replace("/", "_"))
            try:
                _curl(f"{HF}/datasets/{PEXELS2_REPO}/resolve/main/{rel}", local, tok)
            except Exception as ex:
                _log(f"[pexels2] !! download {rel}: {ex}"); continue
            while not stop.is_set():
                try: q.put((i, local), timeout=5); break
                except queue.Full: continue
        q.put((None, None))
    threading.Thread(target=producer, daemon=True).start()

    long_caps = None                      # loaded after the first shard when --limit (smoke) is set
    if not limit:
        long_caps = _load_i1_pexels(os.path.join("out", "cache", "pexels", "raw"), need)
        _log(f"[pexels2] Qwen3-VL captions for {len(long_caps):,} of {len(need):,} ids ({100*len(long_caps)/max(1,len(need)):.1f}%)")

    def work(item):
        pid, b, w, h = item
        try:
            bucket, crop = assign_bucket(w, h, True, f"pexels{pid}")
            if bucket is None: return item, None, "aspect"
            pil = Image.open(io.BytesIO(b))
            return (pid, w, h), (bucket, crop, fit_to_bucket(pil, bucket)), None
        except Exception as ex:
            return item, None, type(ex).__name__

    with ThreadPoolExecutor(workers) as ex:
        while cache.total < want_rows:
            i, local = q.get()
            if i is None: break
            t0 = time.time(); n_shard = 0
            try:
                pairs = []
                for key, wb, meta_j in _iter_tar_pairs(local):
                    pid = str(meta_j.get("id", key))
                    if pid in skip: stats["skip_cdn"] += 1; continue
                    pairs.append((pid, wb, int(meta_j.get("width", 0)) or 640, int(meta_j.get("height", 0)) or 640))
                if long_caps is None:     # smoke mode: captions only for this shard's ids
                    long_caps = _load_i1_pexels(os.path.join("out", "cache", "pexels", "raw"), {p[0] for p in pairs})
                    _log(f"[pexels2] (smoke) captions for {len(long_caps):,} of {len(pairs):,} ids in the first shard")
                items = []
                for p in pairs:
                    if p[0] in long_caps: items.append(p)
                    else: stats["no_caption"] += 1
                for c0 in range(0, len(items), 1024):
                    for meta_t, res, err in ex.map(work, items[c0:c0 + 1024]):
                        if res is None:
                            prog.tick(fail=err != "aspect", drop=err == "aspect"); continue
                        pid, w, h = meta_t; bucket, crop, arr = res
                        caps = long_caps[pid]
                        val = cache.total + sum(len(v) for v in enc.pending.values()) < VAL_PER_SOURCE
                        row = _row("pexels", pid, caps, [first_sentence(caps[0])], crop, w, h, val)
                        if row is None: prog.tick(fail=1); continue
                        enc.add(bucket, arr, row); prog.tick(ok=1); n_shard += 1
                        if cache.total + sum(len(v) for v in enc.pending.values()) >= want_rows: break
                    if cache.total + sum(len(v) for v in enc.pending.values()) >= want_rows: break
                enc.flush()
            except Exception as ex:
                _log(f"[pexels2] !! shard {local}: {type(ex).__name__}: {str(ex)[:120]}")
            try: os.remove(local)
            except FileNotFoundError: pass
            done.add(i)
            cache.save_progress(done_shards=sorted(done), n_shards=len(shards), stats=stats)
            _log(f"[pexels2] shard {i+1}/{len(shards)} -> {n_shard:,} rows in {time.time()-t0:.0f}s "
                 f"(skipped cdn {stats['skip_cdn']:,}, no caption {stats['no_caption']:,})")
    stop.set(); enc.flush()
    cache.save_progress(done_shards=sorted(done), stats=stats, done=len(done) >= len(shards) or bool(limit))
    prog.tick(force=True)
    _log(f"[pexels2] done: {cache.total:,} rows " + str(cache.n))


# ------------------------------------------------------------------ flux ----------------
def _flux_shards():
    import requests
    out = []
    for part in ("Aesthetics-Part01", "Aesthetics-Part02"):
        url = f"{HF}/api/datasets/LucasFang/FLUX-Reason-6M/tree/main/{part}"
        h = dict(UA); tok = _token()
        if tok: h["Authorization"] = f"Bearer {tok}"
        r = requests.get(url, headers=h, timeout=60, params={"recursive": "true"}); r.raise_for_status()
        out += sorted(x["path"] for x in r.json() if x["path"].endswith(".parquet"))
    return out


def ingest_flux(cache_root, limit=0, target=1_200_000, capacity=1_300_000, workers=24, batch=64,
                min_clarity=9, min_structure=9, prefetch=2):
    from PIL import Image
    import pyarrow.parquet as pq
    tmp = os.path.join("out", "cache", "flux", "_pq"); os.makedirs(tmp, exist_ok=True)
    shards = _flux_shards()
    want_rows = limit or target
    need = int(want_rows / (5000 * 0.80)) + 2                       # ~80% survive the score filter
    stride = max(1, len(shards) // need)
    sel = shards[::stride][:need]
    _log(f"[flux] {len(shards)} Aesthetics shards; using {len(sel)} (stride {stride}) for {want_rows:,} rows")

    cache = SubCache(cache_root, "flux", capacity); enc = Encoder(cache, batch)
    done = set(cache.prog.get("done_shards", []))
    prog = Progress("flux", want_rows); prog.ok = cache.total; prog.last = cache.total
    tok = _token()

    q: queue.Queue = queue.Queue(maxsize=prefetch)
    stop = threading.Event()
    def producer():
        for i, rel in enumerate(sel):
            if stop.is_set(): break
            if i in done: continue
            local = os.path.join(tmp, os.path.basename(rel))
            try:
                _curl(f"{HF}/datasets/LucasFang/FLUX-Reason-6M/resolve/main/{rel}", local, tok)
            except Exception as ex:
                _log(f"[flux] !! download {rel}: {ex}"); continue
            while not stop.is_set():
                try: q.put((i, local)); break
                except queue.Full: time.sleep(1)
        q.put((None, None))
    threading.Thread(target=producer, daemon=True).start()

    def work(item):
        rid, b, det, ent, comp = item
        try:
            pil = Image.open(io.BytesIO(b)); w, h = pil.size
            bucket, crop = assign_bucket(w, h, False, f"flux{rid}")
            if bucket is None: return item, None, "aspect"
            return (rid, det, ent, comp, w, h), (bucket, crop, fit_to_bucket(pil, bucket)), None
        except Exception as ex:
            return item, None, type(ex).__name__

    cols = ["id", "image", "caption_detail", "caption_entity", "caption_composition",
            "score_image_clarity", "score_image_structure"]
    with ThreadPoolExecutor(workers) as ex:
        while cache.total < want_rows:
            i, local = q.get()
            if i is None: break
            try:
                pf = pq.ParquetFile(local)
                for rg in range(pf.num_row_groups):
                    if cache.total >= want_rows: break
                    tb = pf.read_row_group(rg, columns=cols).to_pydict()
                    items = []
                    for j in range(len(tb["id"])):
                        if (tb["score_image_clarity"][j] or 0) < min_clarity or (tb["score_image_structure"][j] or 0) < min_structure:
                            continue
                        im = tb["image"][j]; b = im["bytes"] if isinstance(im, dict) else im
                        items.append((tb["id"][j], b, tb["caption_detail"][j], tb["caption_entity"][j], tb["caption_composition"][j]))
                    for meta, res, err in ex.map(work, items):
                        if res is None:
                            prog.tick(fail=err != "aspect", drop=err == "aspect"); continue
                        rid, det, ent, comp, w, h = meta
                        bucket, crop, arr = res
                        short = [c for c in (ent, comp, first_sentence(det)) if c and c.strip()][:1]
                        long = [det] if crop <= 0.20 or not short else [short[0]]
                        val = cache.total + sum(len(v) for v in enc.pending.values()) < VAL_PER_SOURCE
                        row = _row("flux", rid, long, short, crop, w, h, val)
                        if row is None: prog.tick(fail=1); continue
                        enc.add(bucket, arr, row); prog.tick(ok=1)
                        if cache.total + sum(len(v) for v in enc.pending.values()) >= want_rows: break
                enc.flush()
            except Exception as ex:
                _log(f"[flux] !! shard {local}: {type(ex).__name__}: {str(ex)[:100]}")
            try: os.remove(local)
            except FileNotFoundError: pass
            done.add(i); cache.save_progress(done_shards=sorted(done), n_shards=len(sel))
    stop.set(); enc.flush(); cache.save_progress(done_shards=sorted(done), done=cache.total >= want_rows)
    prog.tick(force=True)
    _log(f"[flux] done: {cache.total:,} rows " + str(cache.n))


# ================================================================== 512 px pipeline ======
# ---- network: every download goes through curl (configurable options, resumable, atomic) --------
_PROCS, _PROCS_LOCK = set(), threading.Lock()
_STOP = threading.Event()                 # set when the process winds down: no new downloads, no retries


def _is_hf(url):
    return url.startswith(HF + "/")


def _curl_run(args, url, auth=False, capture=False):
    """Run curl on one URL. The HF token is passed on stdin (never in argv) and only to huggingface.co."""
    tok = _token() if auth and _is_hf(url) else None
    cmd = ["curl", *CURL_OPTS, *args] + (["-K", "-"] if tok else []) + [url]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE if tok else subprocess.DEVNULL,
                         stdout=subprocess.PIPE if capture else None)
    with _PROCS_LOCK: _PROCS.add(p)
    try:
        out, _ = p.communicate(f'header = "Authorization: Bearer {tok}"\n'.encode() if tok else None)
        return p.returncode, out
    finally:
        with _PROCS_LOCK: _PROCS.discard(p)


def _kill_children():
    _STOP.set()
    with _PROCS_LOCK:
        for p in list(_PROCS):
            try: p.kill()
            except Exception: pass


def download(url, out, auth=False, tries=4):
    """curl into out.part, renamed to out once complete, so an existing `out` is always a whole file."""
    if os.path.exists(out): return out
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    part = out + ".part"; rc = None
    for a in range(tries):
        if _STOP.is_set(): raise RuntimeError("stopping")
        rc, _ = _curl_run(["-sSL", "--fail", "--retry", "5", "--retry-delay", "3", "--connect-timeout", "30",
                           "-C", "-", "-o", part], url, auth)
        if rc == 0:
            os.replace(part, out); return out
        if rc == 33 and os.path.exists(part): os.remove(part)       # bad resume range: start over
        time.sleep(3 * (a + 1))
    raise RuntimeError(f"curl failed ({rc}) for {url}")


def download_shared(url, out, auth=False):
    """download() under a file lock: parallel parts share one copy of caption and metadata files."""
    import fcntl
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        return download(url, out, auth)


def _cached_json(path, make):
    """JSON computed once and kept at `path` (written atomically, so parallel parts can race)."""
    if os.path.exists(path): return json.load(open(path))
    v = make(); os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"; json.dump(v, open(tmp, "w")); os.replace(tmp, path)
    return v


def hf_tree(repo, path="", auth=False):
    """[[path, size], ...] of every file under `path` of a dataset repo (HF tree API, all pages)."""
    url = f"{HF}/api/datasets/{repo}/tree/main" + (f"/{path.strip('/')}" if path.strip("/") else "") + "?recursive=true"; out = []
    while url:
        rc, raw = _curl_run(["-sS", "--fail", "--retry", "5", "--connect-timeout", "30", "-D", "-"], url, auth, capture=True)
        if rc != 0: raise RuntimeError(f"listing {repo}/{path} failed (curl {rc})")
        head, _, body = raw.partition(b"\r\n\r\n")
        while body.startswith(b"HTTP/"):                          # 100-continue or proxy blocks
            head, _, body = body.partition(b"\r\n\r\n")
        out += [[x["path"], int(x.get("size", 0))] for x in json.loads(body) if x.get("type") == "file"]
        m = re.search(rb'<([^>]+)>;\s*rel="next"', head)
        url = m.group(1).decode() if m else None
    return out


# ---- captions: people rule (the survey's keyword rule), art filter, joins -----------------------
PERSON = re.compile(r"\b(" + "|".join([
    "person", "persons", "people", "man", "men", "woman", "women", "boy", "boys", "girl", "girls", "child", "children",
    "kid", "kids", "baby", "babies", "toddler", "toddlers", "infant", "teen", "teens", "teenager", "teenagers", "adult", "adults",
    "lady", "ladies", "gentleman", "gentlemen", "guy", "guys", "bride", "groom", "couple", "family", "crowd", "crowds",
    "player", "players", "athlete", "athletes", "worker", "workers", "student", "students", "soldier", "soldiers",
    "dancer", "dancers", "musician", "musicians", "performer", "performers", "rider", "riders", "cyclist", "cyclists",
    "skier", "skiers", "surfer", "surfers", "skateboarder", "tourist", "tourists", "pedestrian", "pedestrians",
    "spectator", "spectators", "audience", "customer", "customers", "vendor", "vendors", "chef", "chefs", "someone",
    "individual", "individuals", "human", "humans", "father", "mother", "son", "daughter", "grandmother", "grandfather",
    "businessman", "businesswoman", "nurse", "doctor", "farmer", "farmers", "fisherman", "fishermen", "officer", "officers",
    "policeman", "monk", "monks", "priest", "hiker", "hikers", "runner", "runners", "swimmer", "swimmers", "climber",
    "photographer", "selfie", "he", "she", "his", "her", "him", "herself", "himself", "they're",
]) + r")\b|男人|女人|女性|男性|人物|孩子|女孩|男孩|人们|女子|男子|老人|婴儿|新娘|新郎|情侣|夫妇|一家", re.I)
NEG = re.compile(r"\b(no|without|absence of|devoid of|free of|lack of|empty of|nor any|not any)\s+(visible\s+|other\s+|discernible\s+)?"
                 r"(people|persons?|humans?|figures?|individuals?)\b[^.]*", re.I)
ART = re.compile(r"\b(engravings?|drawings?|illustrations?|paintings?)\b", re.I)
_LEAD = re.compile(r"(?<=[.!?。！？])\s*")


def people(text):
    """A person word anywhere in `text`, after removing negated mentions ("no people ...")."""
    return bool(PERSON.search(NEG.sub(" ", text or "")))


def people_lead(text):
    """The people rule on a caption's first two sentences (the subject, not a passer-by in the background)."""
    return people(" ".join(_LEAD.split((text or "").strip())[:2]))


def first_sent(s):
    from . import text as T
    p = T.split_sentences(s or "")
    return p[0] if p else (s or "").strip()


def pq_lookup(files, key_col, val_col, keys, key_fn=str, threads=4):
    """{key_fn(key): value} for the `keys` found in parquet `files`, reading `val_col` only in row groups
    that hold a wanted key."""
    import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
    out = {}
    if not keys: return out
    for f in files:
        pf = pq.ParquetFile(f)
        typ = pf.schema_arrow.field(key_col).type
        vs = pa.array([int(k) for k in keys]) if pa.types.is_integer(typ) else pa.array([str(k) for k in keys])
        vs = vs.cast(typ)

        def one(rg):
            p = pq.ParquetFile(f)
            kc = p.read_row_group(rg, columns=[key_col]).column(0)
            m = pc.is_in(kc, value_set=vs)
            if not pc.any(m).as_py(): return []
            t = p.read_row_group(rg, columns=[key_col, val_col]).filter(m)
            return list(zip(t.column(0).to_pylist(), t.column(1).to_pylist()))
        with ThreadPoolExecutor(threads) as ex:
            for pairs in ex.map(one, range(pf.num_row_groups)):
                for k, v in pairs:
                    if v: out[key_fn(k)] = v
    return out


def iter_tar(path):
    """Stream a WebDataset tar: yield (key, {ext: bytes}) per sample (members grouped by key)."""
    import tarfile
    cur = base = None; files = {}
    with tarfile.open(path, mode="r|") as tf:
        for m in tf:
            if not m.isfile(): continue
            name = os.path.basename(m.name); key, _, ext = name.partition(".")
            k = os.path.join(os.path.dirname(m.name), key)
            if k != cur:
                if cur is not None and files: yield base, files
                cur, base, files = k, key, {}
            files[ext.lower()] = tf.extractfile(m).read()
        if cur is not None and files: yield base, files


def iter_parquet(path, cols):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    have = set(pf.schema_arrow.names)
    cols = [c for c in cols if c in have]
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=cols).to_pydict()
        for j in range(len(t[cols[0]])):
            yield {c: t[c][j] for c in cols}


def _img_bytes(v):
    return v.get("bytes") if isinstance(v, dict) else v


# ---- image: bucket with the upscale limit, decode, resize (runs in the worker processes) -------
def choose_bucket(w, h, real, seed, buckets):
    """assign_bucket, then the upscale limit: the image may be enlarged at most MAX_UPSCALE to cover the
    bucket; otherwise the other buckets it qualifies for (crop <= MAX_CROP) are tried by increasing crop.
    -> (bucket, crop, upscale) or (None, "aspect" | "small", upscale)."""
    b, crop = assign_bucket(w, h, real, seed)
    if b is None: return None, "aspect", 0.0
    ar = w / h
    up = lambda k: max(buckets[k][0] / w, buckets[k][1] / h)
    if up(b) <= MAX_UPSCALE: return b, crop, up(b)
    for k in sorted(buckets, key=lambda k: _crop_frac(ar, k)):
        if k != b and _crop_frac(ar, k) <= MAX_CROP and up(k) <= MAX_UPSCALE:
            return k, _crop_frac(ar, k), up(k)
    return None, "small", up(b)


def fit_image(data, seed, real, res):
    """bytes -> ("ok", bucket, crop, uint8 (3,H,W), w, h, upscale) or (reason, w, h, upscale). EXIF rotation
    is applied first, so w, h and the bucket are those of the image as displayed."""
    from PIL import Image, ImageOps
    buckets = RES_BUCKETS[res]
    im = Image.open(io.BytesIO(data))
    W, H = im.size
    try: orient = int(im.getexif().get(0x0112, 1) or 1)
    except Exception: orient = 1
    rot = orient in (5, 6, 7, 8)
    if rot: W, H = H, W
    b, crop, up = choose_bucket(W, H, real, seed, buckets)
    if b is None: return (crop, W, H, up)
    bw, bh = buckets[b]
    if im.format == "JPEG":
        im.draft("RGB", (bh * 2, bw * 2) if rot else (bw * 2, bh * 2))   # DCT downscale, still >= 2x the bucket
    if orient != 1: im = ImageOps.exif_transpose(im)
    im = im.convert("RGB")
    w2, h2 = im.size
    s = max(bw / w2, bh / h2)
    nw, nh = max(bw, round(w2 * s)), max(bh, round(h2 * s))
    im = im.resize((nw, nh), Image.LANCZOS, reducing_gap=3.0 if s < 1 else None)
    l, t = (nw - bw) // 2, (nh - bh) // 2
    im = im.crop((l, t, l + bw, t + bh))
    return ("ok", b, crop, np.ascontiguousarray(np.asarray(im).transpose(2, 0, 1)), W, H, up)


def _decode_job(job):
    data, seed, real, res = job
    t0 = time.perf_counter()
    try: r = fit_image(data, seed, real, res)
    except Exception as ex: r = ("error_" + type(ex).__name__, 0, 0, 0.0)
    return r, time.perf_counter() - t0


def _worker_init():
    signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:                                   # die with the parent, whatever kills it
        import ctypes
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)
    except Exception:
        pass


# ---- sources ---------------------------------------------------------------------------------
class Source:
    """A shard list, a way to fetch one shard, the items in it and the captions of an item.
    caption(item) -> dict(id, long, short, people) or a reason string for skipping the item."""
    name = ""; repo = ""; real = True; people_first = False; group = 1; exts = (".parquet",); auth = False

    def __init__(self, a):
        self.a = a; self.aux = a.aux

    def shard_list(self):
        d = self.a.shards_dir
        if d:
            return [[f, os.path.getsize(os.path.join(d, f))] for f in sorted(os.listdir(d)) if f.endswith(self.exts)]
        return _cached_json(os.path.join(self.a.cache, "lists", f"{self.name}.json"), self.remote_shards)

    def remote_shards(self): raise NotImplementedError

    def shuffled(self, xs):
        xs = sorted(xs); random.Random(f"tinydit-{self.name}").shuffle(xs); return xs

    def fetch(self, rel):
        if self.a.shards_dir:
            p = os.path.join(self.a.shards_dir, rel)
            if not os.path.exists(p): raise FileNotFoundError(p)
            return p
        return download(f"{HF}/datasets/{self.repo}/resolve/main/{rel}",
                        os.path.join(self.a.tmp, rel.replace("/", "_")), self.auth)

    def release(self, payload):
        if isinstance(payload, str) and not self.a.keep_shards:
            try: os.remove(payload)
            except FileNotFoundError: pass

    def keys(self, payload): return []
    def join(self, keys): pass
    def items(self, payload): raise NotImplementedError

    def finalize(self, cap, crop):
        return cap["long"], cap["short"]


class PexelsTars(Source):
    """The gated HF copy of Pexels (WebP, short side <= 640, train split = the ids i1 captions cover)."""
    name = "pexels"; repo = "animetimm/pexels-tagger-v0-w640-ws-full"; people_first = True; exts = (".tar",); auth = True

    def remote_shards(self):
        return sorted(x for x in hf_tree(self.repo, "train", auth=True) if x[0].endswith(".tar"))

    def _caption_files(self):
        if not hasattr(self, "_files"):
            lst = _cached_json(os.path.join(self.aux, "i1_pexels.json"),
                               lambda: [x for x in hf_tree("zlab-princeton/i1-captions", "pexels") if x[0].endswith(".parquet")])
            self._files = [download_shared(f"{HF}/datasets/zlab-princeton/i1-captions/resolve/main/{p}",
                                           os.path.join(self.aux, "i1", p.replace("/", "_"))) for p, _ in lst]
            self._pcb = download_shared(f"{HF}/datasets/bghira/photo-concept-bucket/resolve/main/photo-concept-bucket.parquet",
                                        os.path.join(self.aux, "photo-concept-bucket.parquet"))
        return self._files, self._pcb

    def keys(self, payload):
        out = []
        for key, f in iter_tar(payload):
            try: out.append(str(json.loads(f["json"]).get("id", key)))
            except Exception: out.append(key)
        return out

    def join(self, keys):
        files, pcb = self._caption_files()
        self.long = pq_lookup(files, "key", "caption1", keys, threads=self.a.threads)
        self.cog = pq_lookup([pcb], "id", "cogvlm_caption", keys, threads=self.a.threads)

    def items(self, payload):
        for key, f in iter_tar(payload):
            img = f.get("webp") or f.get("jpg") or f.get("png")
            try: pid = str(json.loads(f["json"]).get("id", key)) if "json" in f else key
            except Exception: pid = key
            yield {"key": pid, "data": img}

    def caption(self, it):
        c1 = self.long.get(it["key"])
        if not c1: return "no_caption"
        return dict(id=it["key"], long=[c1], short=[self.cog.get(it["key"]) or first_sent(c1)], people=people_lead(c1))


class Megalith(Source):
    """Megalith-10M (Flickr public domain / CC0) bytes from moondream/megalith-mdqa; long captions joined from
    i1 megalith10m. The mdqa files hold random key ranges, the i1 files random keys: joins run once per
    group of shards."""
    name = "megalith"; repo = "moondream/megalith-mdqa"; group = 8

    def remote_shards(self):
        return self.shuffled(x for x in hf_tree(self.repo) if x[0].startswith("part-") and x[0].endswith(".parquet"))

    def keys(self, payload):
        import pyarrow.parquet as pq
        return [f"{int(k):09d}" for k in pq.read_table(payload, columns=["key"]).column(0).to_pylist()]

    def join(self, keys):
        if not hasattr(self, "_files"):
            lst = _cached_json(os.path.join(self.aux, "i1_megalith.json"),
                               lambda: [x for x in hf_tree("zlab-princeton/i1-captions", "megalith10m") if x[0].endswith(".parquet")])
            self._files = [download_shared(f"{HF}/datasets/zlab-princeton/i1-captions/resolve/main/{p}",
                                           os.path.join(self.aux, "i1", p.replace("/", "_"))) for p, _ in lst]
        self.long = pq_lookup(self._files, "key", "caption1", keys, threads=self.a.threads)

    def items(self, payload):
        for r in iter_parquet(payload, ["key", "image", "caption"]):
            yield {"key": f"{int(r['key']):09d}", "data": _img_bytes(r["image"]), "moondream": r.get("caption")}

    def caption(self, it):
        c1 = self.long.get(it["key"])
        if not c1: return "no_caption"
        return dict(id=it["key"], long=[c1], short=[it.get("moondream") or first_sent(c1)], people=people_lead(c1))


class CCBY(Source):
    """CommonCatalog CC-BY 3M, the 1024-base export (JPEG q95, pre-cropped to SDXL-style buckets). The tar key
    (sha256 of the source JPEG) is kept as the row id: it joins back to the photo and its author."""
    name = "ccby"; repo = "data-archetype/commoncatalog_cc_by_3m_1024"; people_first = True; exts = (".tar",)

    def remote_shards(self):
        p = download_shared(f"{HF}/datasets/{self.repo}/resolve/main/manifest.json", os.path.join(self.aux, "ccby_manifest.json"))
        m = json.load(open(p))
        return self.shuffled([f"buckets/{b}/{s['name']}", int(s["bytes"])] for b, info in m["buckets"].items() for s in info["shards"])

    def items(self, payload):
        for key, f in iter_tar(payload):
            yield {"key": key, "data": f.get("jpg") or f.get("jpeg") or f.get("png") or f.get("webp"),
                   "cap": (f.get("txt") or b"").decode("utf-8", "replace").strip()}

    def caption(self, it):
        c = it["cap"]
        if not c: return "no_caption"
        return dict(id=it["key"], long=[c], short=[first_sent(c)], people=people_lead(c))


class OpenImages(Source):
    """Open Images V7 images with Qwen3-VL captions (Fhrozen/openimages-narratives-v2)."""
    name = "openimages"; repo = "Fhrozen/openimages-narratives-v2"; people_first = True

    def remote_shards(self):
        return self.shuffled(x for x in hf_tree(self.repo, "data") if x[0].startswith("data/train_") and x[0].endswith(".parquet"))

    def items(self, payload):
        for r in iter_parquet(payload, ["ImageId", "image", "caption"]):
            yield {"key": str(r["ImageId"]), "data": _img_bytes(r["image"]), "cap": (r.get("caption") or "").strip()}

    def caption(self, it):
        c = it["cap"]
        if not c: return "no_caption"
        if ART.search(c): return "art"
        return dict(id=it["key"], long=[c], short=[first_sent(c)], people=people_lead(c))


class Coco(Source):
    """COCO train2017 images whose Flickr licence allows this use (ids 4 BY, 5 BY-SA, 7 no known restrictions),
    fetched from images.cocodataset.org with no credentials. Shards are chunks of the sorted image list."""
    name = "coco"; LICENCES = (4, 5, 7); CHUNK = 1000

    def _load(self):
        if hasattr(self, "images"): return
        z = download_shared("http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
                            os.path.join(self.aux, "coco_annotations_trainval2017.zip"))
        ann = json.loads(zipfile.ZipFile(z).read("annotations/captions_train2017.json"))
        caps = {}
        for x in ann["annotations"]: caps.setdefault(x["image_id"], []).append(x["caption"].strip())
        self.caps = caps
        self.images = sorted([im for im in ann["images"] if im.get("license") in self.LICENCES and im["id"] in caps],
                             key=lambda x: x["id"])
        g = download_shared(f"{HF}/datasets/laion/220k-GPT4Vision-captions-from-LIVIS/resolve/main/lvis_caption_url.parquet",
                            os.path.join(self.aux, "lvis_caption_url.parquet"))
        import pyarrow.parquet as pq
        t = pq.read_table(g, columns=["url", "caption"]).to_pydict(); gpt = {}
        for u, c in zip(t["url"], t["caption"]):
            if "/train2017/" in u and c:
                try: gpt.setdefault(int(u.rsplit("/", 1)[1].split(".")[0]), []).append(c.strip())
                except ValueError: pass
        self.gpt = gpt
        _log(f"[coco] {len(self.images):,} train2017 images with licence {self.LICENCES}; GPT-4V captions for "
             f"{sum(1 for im in self.images if im['id'] in gpt):,} of them")

    def shard_list(self):
        self._load()
        return [[f"chunk{i:04d}", 0] for i in range(math.ceil(len(self.images) / self.CHUNK))]

    def fetch(self, rel):
        import requests
        self._load()
        i = int(rel[5:]); ims = self.images[i * self.CHUNK:(i + 1) * self.CHUNK]
        s = requests.Session(); s.trust_env = False            # no netrc, no proxies: plain anonymous GETs
        def get(im):
            if self.a.shards_dir:
                p = os.path.join(self.a.shards_dir, im["file_name"])
                if os.path.exists(p): return im, open(p, "rb").read()
            for k in range(4):
                try:
                    r = s.get("http://images.cocodataset.org/train2017/" + im["file_name"], headers=UA, timeout=30)
                    if r.status_code == 200 and r.content: return im, r.content
                    if r.status_code in (403, 404, 410): return im, None
                except Exception:
                    pass
                time.sleep(1.5 * (k + 1))
            return im, None
        with ThreadPoolExecutor(32) as ex:
            return list(ex.map(get, ims))

    def release(self, payload): pass

    def items(self, payload):
        for im, b in payload:
            yield {"key": str(im["id"]), "data": b, "im": im}

    def caption(self, it):
        if it["data"] is None: return "fetch_error"
        i = it["im"]["id"]; long = self.gpt.get(i, []); short = self.caps[i][:5]
        return dict(id=it["key"], long=long or list(short), short=short, people=people_lead((long or short)[0]))


class Flux(Source):
    """FLUX-Reason-6M Aesthetics: clarity >= 9, structure >= 9, and no person named anywhere in caption_detail or
    caption_original, so every person in training is a real photograph. Captions as at 256 px."""
    name = "flux"; repo = "LucasFang/FLUX-Reason-6M"; real = False
    COLS = ["id", "image", "caption_detail", "caption_entity", "caption_composition", "caption_original",
            "score_image_clarity", "score_image_structure"]

    def remote_shards(self):
        return self.shuffled(x for x in hf_tree(self.repo) if x[0].startswith("Aesthetics-Part") and x[0].endswith(".parquet"))

    def items(self, payload):
        for r in iter_parquet(payload, self.COLS):
            r["key"] = str(r["id"]); r["data"] = _img_bytes(r.pop("image")); yield r

    def caption(self, it):
        if (it.get("score_image_clarity") or 0) < 9 or (it.get("score_image_structure") or 0) < 9: return "score"
        det, orig = it.get("caption_detail") or "", it.get("caption_original") or ""
        if people(det) or people(orig): return "people"
        short = [c for c in (it.get("caption_entity"), it.get("caption_composition"), first_sent(det)) if c and c.strip()][:1]
        return dict(id=it["key"], long=[det] if det else [], short=short, people=False)

    def finalize(self, cap, crop):
        long = cap["long"] if (crop <= 0.20 or not cap["short"]) else [cap["short"][0]]
        return long, cap["short"]


SOURCE_CLASSES = {c.name: c for c in (PexelsTars, Megalith, CCBY, OpenImages, Coco, Flux)}


# ---- the driver ------------------------------------------------------------------------------
class Selector:
    """People-first: people and other images are taken in a share:(1-share) ratio from what is read; the rest
    are skipped before decoding. Counts include rows in flight (selected, not yet written)."""
    def __init__(self, target, people_first, p=0, o=0, share=PEOPLE_SHARE):
        self.target, self.pf, self.share = target, people_first, share
        self.p, self.o = p, o                   # selected (written + in flight)
        self.pa, self.oa = p, o                 # written
        self.p_quota = math.ceil(share * target) if people_first else target

    def room(self):
        return self.target - self.p - self.o

    def want(self, is_people):
        if self.room() <= 0: return False
        if not self.pf: return True
        if is_people: return self.p < self.p_quota
        return self.o < min(self.target - self.p_quota, self.p * (1 - self.share) / self.share + 1)

    def take(self, is_people):
        if is_people: self.p += 1
        else: self.o += 1

    def fail(self, is_people):
        if is_people: self.p -= 1
        else: self.o -= 1

    def written(self, is_people):
        if is_people: self.pa += 1
        else: self.oa += 1


def _raise_exit(*_):
    raise SystemExit(143)


def _part(s):
    i, n = (int(x) for x in s.split("/"))
    assert 0 <= i < n, f"--part {s}: need 0 <= i < n"
    return i, n


def run_source(name, a):
    """Stream one source (or one part of it) into its sub-cache src_<name>[_p<i>]. Resumable: progress.json holds
    the part's shard list, the shard and item position of the last checkpoint and the counts; rows written
    after it are cut on restart and redone."""
    import multiprocessing as mp, itertools
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false"); os.environ.setdefault("RAYON_NUM_THREADS", "2")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    res = a.res; buckets = RES_BUCKETS[res]; part, nparts = a.part
    src = SOURCE_CLASSES[name](a)
    if a.group: src.group = a.group
    total = a.limit or a.target or TARGETS_512[name]
    t_part = total // nparts + (1 if part < total % nparts else 0)
    v_tot = VAL_PER_RES.get(res, VAL_PER_SOURCE); v_part = v_tot // nparts + (1 if part < v_tot % nparts else 0)
    v_part = min(v_part, t_part)
    sub = name if nparts == 1 else f"{name}_p{part}"
    a.tmp = os.path.join(a.tmp or os.path.join(a.cache, "_dl"), sub)
    a.aux = a.aux or os.path.join(a.cache, "_aux"); src.aux = a.aux
    pool = mp.get_context("fork").Pool(a.workers, initializer=_worker_init)   # before CUDA and before any thread
    prev = signal.signal(signal.SIGTERM, _raise_exit)
    stop = threading.Event()
    try:
        import pyarrow as pa
        pa.set_cpu_count(max(1, a.threads)); pa.set_io_thread_count(max(1, a.threads))
        cache = SubCache(a.cache, sub, t_part + 64, buckets, v_part, truncate=True)
        prog = cache.prog
        if prog.get("done") and prog.get("target") == t_part:
            _log(f"[{sub}] already done: {cache.total:,} rows"); return
        if "shards" not in prog:
            allsh = src.shard_list()
            prog.update(source=name, res=res, part=[part, nparts], shards=allsh[part::nparts], si=0, pos=0,
                        people=0, other=0, stats={})
        prog.update(target=t_part, val=v_part, done=False)
        cache.save_progress()
        mine = prog["shards"]; stats = prog["stats"]
        _log(f"[{sub}] target {t_part:,} rows (val {v_part}), {len(mine)} shards for this part, resuming at shard "
             f"{prog['si']} item {prog['pos']} with {cache.total:,} rows; workers {a.workers}, batch {a.batch}, {a.device}")
        import torch
        torch.set_num_threads(max(1, a.threads))
        if a.device.startswith("cuda"): torch.cuda.set_device(torch.device(a.device))
        enc = Encoder(cache, a.batch, a.models, a.device, a.ae_dtype)
        prog["ae_dtype"] = a.ae_dtype
        from transformers import AutoTokenizer
        from . import text as T
        tok = AutoTokenizer.from_pretrained(os.path.join(a.models, "t5"))
        sel = Selector(t_part, src.people_first, prog["people"], prog["other"])
        rate = {"dl_bytes": 0, "dl_s": 0.0, "dec_n": 0, "dec_s": 0.0, "t0": time.time(), "rows0": cache.total}

        q: queue.Queue = queue.Queue(maxsize=1)
        def fetch_one(rel):
            if stop.is_set(): return None
            t0 = time.time()
            try:
                payload = src.fetch(rel)
                n = None
                if isinstance(payload, str) and not a.shards_dir and os.path.getmtime(payload) >= t0 - 1:   # fetched now, not
                    n = os.path.getsize(payload)                                                          # left from a stop
                elif isinstance(payload, list): n = sum(len(x[1]) for x in payload if x[1])     # coco: (image, bytes)
                if n is not None:
                    rate["dl_bytes"] += n; rate["dl_s"] += time.time() - t0
                return payload
            except Exception as ex:
                if not stop.is_set(): _log(f"[{sub}] !! fetch {rel}: {type(ex).__name__}: {str(ex)[:160]}")
                return None

        def producer():
            """Downloads up to --prefetch shards at once and hands them over in shard order; None = no more."""
            from collections import deque
            try:
                with ThreadPoolExecutor(max(1, a.prefetch)) as ex:
                    todo = iter(range(prog["si"], len(mine))); win = deque()
                    def more():
                        j = None if stop.is_set() else next(todo, None)
                        if j is not None: win.append((j, mine[j][0], ex.submit(fetch_one, mine[j][0])))
                    for _ in range(max(1, a.prefetch)): more()
                    while win and not stop.is_set():
                        j, rel, fut = win.popleft(); payload = fut.result()
                        while not stop.is_set():
                            try: q.put((j, rel, payload), timeout=5); break
                            except queue.Full: continue
                        more()
            except Exception as ex:
                if not stop.is_set(): _log(f"[{sub}] !! producer: {type(ex).__name__}: {str(ex)[:200]}")
            finally:
                while not stop.is_set():
                    try: q.put(None, timeout=5); break
                    except queue.Full: continue
        threading.Thread(target=producer, daemon=True).start()

        def bump(k, n=1): stats[k] = stats.get(k, 0) + n

        def checkpoint(si, pos, **kw):
            prog.update(si=si, pos=pos, people=sel.pa, other=sel.oa, stats=stats, **kw)
            dt = time.time() - rate["t0"]
            prog["rates"] = {"rows_per_s": round((cache.total - rate["rows0"]) / max(dt, 1e-6), 1),
                             "download_MB_per_s_per_stream": round(rate["dl_bytes"] / 1e6 / max(rate["dl_s"], 1e-6), 1),
                             "download_streams": a.prefetch, "download_GB": round(rate["dl_bytes"] / 1e9, 2),
                             "decode_img_per_s_per_proc": round(rate["dec_n"] / max(rate["dec_s"], 1e-6), 1),
                             "ae_img_per_s": round(enc.gpu_n / max(enc.gpu_s, 1e-6), 1),
                             "gpu_peak_GB": round(torch.cuda.max_memory_reserved() / 1e9, 1) if a.device.startswith("cuda") else 0}
            cache.save_progress()

        def pick(chunk):
            """-> (selected (caption, bytes) pairs, counts of this chunk; added to stats when its rows are written,
            so a resumed run that reads the chunk again does not count it twice)"""
            out, cnt = [], {}
            def c(k): cnt[k] = cnt.get(k, 0) + 1
            for it in chunk:
                c("read")
                if it.get("data") is None and name != "coco": c("no_image"); continue
                cap = src.caption(it)
                if isinstance(cap, str): c(cap); continue
                if not sel.want(cap["people"]): c("not_selected"); continue
                sel.take(cap["people"]); out.append((cap, it["data"]))
            return out, cnt

        def write(cands, results):
            ok = []
            for cap, (r, secs) in zip(cands, results):
                rate["dec_n"] += 1; rate["dec_s"] += secs
                if r[0] != "ok":
                    bump(r[0] if not r[0].startswith("error_") else "decode_error"); sel.fail(cap["people"]); continue
                ok.append((cap, r))
            flat, spans = [], []
            rows = []
            for cap, r in ok:
                _, b, crop, arr, w, h, up = r
                long, short = src.finalize(cap, crop)
                row = _row(name, cap["id"], long, short, crop, w, h, False)
                if row is None: bump("no_caption"); sel.fail(cap["people"]); continue
                ss = [T.split_sentences(c) for c in row["long"]]
                spans.append([len(x) for x in ss]); flat += [s for x in ss for s in x]
                rows.append((cap, b, arr, up, row))
            ntok = T.sentence_tokens(tok, flat) if flat else []
            k = 0
            for (cap, b, arr, up, row), sp in zip(rows, spans):
                lt = []
                for n in sp: lt.append(ntok[k:k + n]); k += n
                row["long_tok"] = lt; row["ppl"] = bool(cap["people"])
                if cache.total + enc.n_pending() >= t_part: sel.fail(cap["people"]); continue
                row["val"] = (cache.total + enc.n_pending()) < v_part
                if up > 1.0: bump("upscaled")
                enc.add(b, arr, row); sel.written(cap["people"]); bump("ok")
            enc.flush()

        def run_shard(j, payload):
            skip = prog["pos"] if j == prog["si"] else 0
            it = src.items(payload)
            for _ in itertools.islice(it, skip): pass
            pos = skip; inflight = None; exhausted = False
            while True:
                nxt = None
                if not exhausted and sel.room() > 0:
                    chunk = list(itertools.islice(it, a.chunk))
                    exhausted = len(chunk) < a.chunk
                    picked, cnt = pick(chunk); pos += len(chunk); del chunk
                    cands = [c for c, _ in picked]
                    jobs = [(d, f"{name}{c['id']}", src.real, res) for c, d in picked]; del picked
                    nxt = (pos, cands, pool.map_async(_decode_job, jobs, chunksize=max(1, len(jobs) // (4 * a.workers))) if jobs else None, cnt)
                if inflight is not None:
                    p0, cands0, ar0, cnt0 = inflight
                    for k, v in cnt0.items(): bump(k, v)
                    write(cands0, ar0.get() if ar0 is not None else [])
                    checkpoint(j, p0)
                    if time.time() - last_log[0] > 120:
                        last_log[0] = time.time(); r = prog["rates"]
                        _log(f"[{sub}]   shard {j + 1}/{len(mine)} item {p0:,} | rows {cache.total:,}/{t_part:,} | "
                             f"{r['rows_per_s']} rows/s, AE {r['ae_img_per_s']} img/s, decode {r['decode_img_per_s_per_proc']} img/s/proc")
                inflight = nxt
                if inflight is None and (exhausted or sel.room() <= 0): break
            return exhausted

        last_log = [time.time()]
        done_sh, rows0 = 0, cache.total
        while sel.pa + sel.oa < t_part:
            # shards per caption join: 2 at first, then as many as the remaining rows need (at the rows per
            # shard seen so far), at most src.group, so the last join does not wait for shards it will not use
            want = min(src.group, 2)
            if done_sh and src.group > 1:
                per = max(1.0, (cache.total - rows0) / done_sh)
                want = max(1, min(src.group, math.ceil((t_part - cache.total) / per)))
            group = []
            while len(group) < want:
                x = q.get()
                if x is None: break
                group.append(x)
            if not group: break
            live = [g for g in group if g[2] is not None]
            if live and src.group >= 1 and type(src).keys is not Source.keys:
                t0 = time.time(); keys = set()
                for g in live: keys.update(src.keys(g[2]))
                src.join(keys)
                _log(f"[{sub}] captions for {len(getattr(src, 'long', {})):,} of {len(keys):,} ids "
                     f"({len(live)} shard{'s' if len(live) > 1 else ''}) in {time.time() - t0:.0f}s")
            for j, rel, payload in group:
                if payload is None:
                    bump("shard_error"); checkpoint(j + 1, 0); continue
                t0 = time.time(); n0 = cache.total
                if sel.pa + sel.oa < t_part:
                    try:
                        run_shard(j, payload)
                    except (SystemExit, KeyboardInterrupt):
                        raise
                    except Exception as ex:
                        _log(f"[{sub}] !! shard {rel}: {type(ex).__name__}: {str(ex)[:200]}"); bump("shard_error")
                        enc.flush(); sel.p, sel.o = sel.pa, sel.oa     # whatever was in flight is lost
                src.release(payload); done_sh += 1
                if sel.pa + sel.oa >= t_part:
                    checkpoint(j, prog["pos"]); break         # target reached inside this shard
                checkpoint(j + 1, 0)
                r = prog["rates"]
                _log(f"[{sub}] shard {j + 1}/{len(mine)} {rel}: +{cache.total - n0:,} rows in {time.time() - t0:.0f}s | "
                     f"rows {cache.total:,}/{t_part:,} (people {sel.pa:,}, other {sel.oa:,}) | {r['rows_per_s']} rows/s, "
                     f"download {r['download_MB_per_s_per_stream']} MB/s x{a.prefetch}, decode {r['decode_img_per_s_per_proc']} img/s/proc, "
                     f"AE {r['ae_img_per_s']} img/s (peak {r['gpu_peak_GB']} GB) | " + ", ".join(f"{k} {v:,}" for k, v in sorted(stats.items())))
        stop.set(); _kill_children()
        enc.flush()
        if not a.shards_dir and not a.keep_shards: shutil.rmtree(a.tmp, ignore_errors=True)
        short = t_part - cache.total
        checkpoint(prog["si"], prog["pos"], done=True, short=max(0, short))
        _log(f"[{sub}] done: {cache.total:,} rows {cache.n}" + (f" ({short:,} short of the target: shards ran out)" if short > 0 else "")
             + f" | people {sel.pa:,}, other {sel.oa:,} | rates {prog['rates']} | " + ", ".join(f"{k} {v:,}" for k, v in sorted(stats.items())))
    except (SystemExit, KeyboardInterrupt):
        p = locals().get("prog") or {}
        _log(f"[{sub}] stopped; the same command resumes at shard {p.get('si')} item {p.get('pos')} ({p.get('total', 0):,} rows kept)")
        raise
    finally:
        stop.set()
        signal.signal(signal.SIGTERM, prev)
        pool.terminate(); _kill_children()


# ------------------------------------------------------------------ merge / check -------
def _ingest_summary(cache_root, srcs):
    """Per source: the counts every part saved in progress.json, summed (stats, people/other, targets, rates)."""
    out = {}
    for s in srcs:
        p = os.path.join(cache_root, s, "progress.json")
        if not os.path.exists(p): continue
        g = json.load(open(p)); name = g.get("source") or re.sub(r"_p\d+$", "", s[4:])
        o = out.setdefault(name, {"parts": 0, "rows": 0, "target": 0, "short": 0, "people": 0, "other": 0, "stats": {}, "rates": []})
        o["parts"] += 1; o["rows"] += int(g.get("total", 0)); o["target"] += int(g.get("target", 0))
        o["short"] += int(g.get("short", 0)); o["people"] += int(g.get("people", 0)); o["other"] += int(g.get("other", 0))
        for k, v in g.get("stats", {}).items(): o["stats"][k] = o["stats"].get(k, 0) + v
        if g.get("rates"): o["rates"].append(g["rates"])
    return out


def merge(cache_root, remove_src=False, stats_rows=40_000, exclude=(), res=256, stats_file=None):
    """exclude: sub-cache names still being written (e.g. src_pexels2) that must be left alone and
    added later with --append.

    res 512: stats.json is a byte copy of `stats_file` (the whitening the pretrained model was trained with);
    the mean/std measured here go into meta.json for information. With remove_src each bucket of the
    sub-caches is deleted as soon as it is merged, so the peak disk use is one copy plus one bucket."""
    buckets = RES_BUCKETS[res]
    if res != 256 and not (stats_file and os.path.exists(stats_file)):
        raise SystemExit(f"--res {res}: pass --stats <the pretrained model's stats.json>")
    srcs = [d for d in sorted(os.listdir(cache_root)) if d.startswith("src_") and os.path.isdir(os.path.join(cache_root, d))
            and d not in set(exclude)]
    if exclude: print(f"  merge: excluding {sorted(set(exclude))}", flush=True)
    if not srcs: raise SystemExit("no src_* sub-caches found")
    _log(f"[merge] sources: {srcs}")
    summary = _ingest_summary(cache_root, srcs) if res != 256 else None
    tot_sum = np.zeros(LATENT_CH, np.float64); tot_sq = np.zeros(LATENT_CH, np.float64); cnt = 0
    rng = np.random.default_rng(0)
    for b, (bw, bh) in buckets.items():
        parts = []
        for s in srcs:
            d = os.path.join(cache_root, s, b); rp = os.path.join(d, "rows.jsonl")
            n = sum(1 for l in open(rp) if l.strip()) if os.path.exists(rp) else 0
            if n: parts.append((s, d, n))
        n_tot = sum(p[2] for p in parts)
        od = os.path.join(cache_root, b); os.makedirs(od, exist_ok=True)
        lat_out = np.lib.format.open_memmap(os.path.join(od, "lat.npy"), mode="w+", dtype=np.float16,
                                            shape=(max(n_tot, 1), LATENT_CH, bh // F, bw // F))
        rows_out = open(os.path.join(od, "rows.jsonl"), "w"); vals = []; i = 0
        for s, d, n in parts:
            lat = np.load(os.path.join(d, "lat.npy"), mmap_mode="r")
            for c0 in range(0, n, 4096):
                c1 = min(n, c0 + 4096); lat_out[i + c0:i + c1] = lat[c0:c1]
            nv = 0
            for line in open(os.path.join(d, "rows.jsonl")):
                if line.strip():
                    rows_out.write(line if line.endswith("\n") else line + "\n")
                    if '"val": true' in line: nv += 1
            vi = np.load(os.path.join(d, "val_images.npy"), mmap_mode="r")
            vals.append(np.asarray(vi[:min(nv, vi.shape[0])]))
            k = min(n, max(1, stats_rows * n // max(1, sum(p[2] for p in parts) * len(buckets))))
            idx = np.sort(rng.choice(n, size=min(n, k), replace=False))
            for c0 in range(0, len(idx), 256 if res != 256 else len(idx)):   # bounded memory at 512
                zs = lat[idx[c0:c0 + (256 if res != 256 else len(idx))]].astype(np.float64)
                tot_sum += zs.sum(axis=(0, 2, 3)); tot_sq += (zs ** 2).sum(axis=(0, 2, 3)); cnt += zs.shape[0] * zs.shape[2] * zs.shape[3]
            i += n
            del lat, vi
        rows_out.close(); lat_out.flush(); del lat_out
        v = np.concatenate(vals) if vals else np.zeros((0, 3, bh, bw), np.uint8)
        np.save(os.path.join(od, "val_images.npy"), v)
        _log(f"[merge] {b}: {n_tot:,} rows, {v.shape[0]} val images " + ", ".join(f"{s[4:]}={n}" for s, _, n in parts))
        if remove_src and res != 256:
            for s in srcs: shutil.rmtree(os.path.join(cache_root, s, b), ignore_errors=True)
    mean = tot_sum / max(cnt, 1); std = np.sqrt(np.maximum(tot_sq / max(cnt, 1) - mean ** 2, 1e-8))
    meta = {"ae": AE_NAME, "latent_ch": LATENT_CH, "buckets": {k: list(v) for k, v in buckets.items()},
            "sources": sorted(_row_sources(cache_root, buckets)), "merged": [s[4:] for s in srcs]}
    if res == 256:
        json.dump({"mean": mean.tolist(), "std": std.tolist()}, open(os.path.join(cache_root, "stats.json"), "w"), indent=1)
        _log(f"[merge] stats: std range {std.min():.3f}-{std.max():.3f}; wrote meta.json, stats.json")
    else:
        shutil.copyfile(stats_file, os.path.join(cache_root, "stats.json"))
        ref = json.load(open(stats_file)); m0, s0 = np.array(ref["mean"]), np.array(ref["std"])
        meta.update(res=res, weights=dict(WEIGHTS_512), val_per_source=VAL_PER_RES[res],
                    stats_file_sha256=hashlib.sha256(open(stats_file, "rb").read()).hexdigest(),
                    latent_mean=mean.tolist(), latent_std=std.tolist(),
                    latent_vs_stats={"max_abs_mean_diff_in_std": float(np.max(np.abs(mean - m0) / s0)),
                                     "std_ratio_min": float(np.min(std / s0)), "std_ratio_max": float(np.max(std / s0)),
                                     "std_ratio_mean": float(np.mean(std / s0))},
                    ingest=summary)
        _log(f"[merge] stats.json copied from {stats_file}; measured here: mean differs by at most "
             f"{meta['latent_vs_stats']['max_abs_mean_diff_in_std']:.3f} std, std ratio "
             f"{meta['latent_vs_stats']['std_ratio_min']:.3f}-{meta['latent_vs_stats']['std_ratio_max']:.3f}")
    json.dump(meta, open(os.path.join(cache_root, "meta.json"), "w"), indent=1)
    if remove_src:
        for s in srcs: shutil.rmtree(os.path.join(cache_root, s))
        _log("[merge] removed sub-caches")


def _row_sources(cache_root, buckets=BUCKETS):
    """Distinct `src` values present in the final rows.jsonl files (cheap string scan)."""
    out = set()
    for b in buckets:
        rp = os.path.join(cache_root, b, "rows.jsonl")
        if not os.path.exists(rp): continue
        for line in open(rp):
            i = line.find('"src": "')
            if i >= 0:
                j = line.find('"', i + 8); out.add(line[i + 8:j])
    return out


def _count_lines(p):
    return sum(1 for l in open(p) if l.strip()) if os.path.exists(p) else 0


def append_subcache(cache_root, src_dir, headroom=0, force=False):
    """Append one sub-cache (e.g. `src_pexels2`) to an already merged cache without touching
    stats.json or the order of existing rows. Per bucket: latents go into free capacity of
    lat.npy (rows beyond the current rows.jsonl line count) or, if there is not enough, the
    memmap is rewritten into a larger file (old rows first, unchanged); rows.jsonl gets the new
    lines; val_images.npy gets the new val images after the existing ones, so it stays aligned
    with the val rows in rows.jsonl order. Run only while no trainer has the cache open."""
    sd = os.path.join(cache_root, src_dir)
    if not os.path.isdir(sd): raise SystemExit(f"{sd} not found")
    meta_p = os.path.join(cache_root, "meta.json")
    if not os.path.exists(meta_p): raise SystemExit("cache has no meta.json: run a plain merge first")
    meta = json.load(open(meta_p))
    name = src_dir[4:] if src_dir.startswith("src_") else src_dir
    if name in meta.get("merged", []) and not force:
        raise SystemExit(f"{name} is already merged into {cache_root} (use --force to append again)")
    _log(f"[append] {src_dir} -> {cache_root} (stats.json left untouched)")
    total_new = 0
    for b, (bw, bh) in BUCKETS.items():
        d = os.path.join(sd, b); rp_new = os.path.join(d, "rows.jsonl")
        n_new = _count_lines(rp_new)
        od = os.path.join(cache_root, b); os.makedirs(od, exist_ok=True)
        rp_old = os.path.join(od, "rows.jsonl"); lp_old = os.path.join(od, "lat.npy"); vp_old = os.path.join(od, "val_images.npy")
        n_old = _count_lines(rp_old)
        if n_new == 0:
            _log(f"[append] {b}: nothing to add ({n_old:,} rows stay)"); continue
        lat_new = np.load(os.path.join(d, "lat.npy"), mmap_mode="r")
        shape_tail = (LATENT_CH, bh // F, bw // F)
        if os.path.exists(lp_old):
            lat_old = np.load(lp_old, mmap_mode="r+")
            assert lat_old.shape[1:] == shape_tail and lat_old.shape[0] >= n_old, f"{lp_old} inconsistent with rows.jsonl"
        else:
            lat_old = None
        cap_old = lat_old.shape[0] if lat_old is not None else 0
        if cap_old >= n_old + n_new:                          # free capacity: write in place
            for c0 in range(0, n_new, 4096):
                c1 = min(n_new, c0 + 4096); lat_old[n_old + c0:n_old + c1] = lat_new[c0:c1]
            lat_old.flush(); grown = False
        else:                                                  # grow: rewrite into a larger file
            tmp = lp_old + ".growing"
            big = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n_old + n_new + headroom, *shape_tail))
            for c0 in range(0, n_old, 4096):
                c1 = min(n_old, c0 + 4096); big[c0:c1] = lat_old[c0:c1]
            for c0 in range(0, n_new, 4096):
                c1 = min(n_new, c0 + 4096); big[n_old + c0:n_old + c1] = lat_new[c0:c1]
            big.flush(); del big, lat_old
            os.replace(tmp, lp_old); grown = True
        # val images: existing ones first (rows order), then the new sub-cache's val rows
        nv_new = 0
        for line in open(rp_new):
            if '"val": true' in line: nv_new += 1
        vi_new = np.load(os.path.join(d, "val_images.npy"), mmap_mode="r")
        nv_new = min(nv_new, vi_new.shape[0])
        vi_old = np.load(vp_old, mmap_mode="r") if os.path.exists(vp_old) else np.zeros((0, 3, bh, bw), np.uint8)
        v = np.concatenate([np.asarray(vi_old), np.asarray(vi_new[:nv_new])]) if (vi_old.shape[0] or nv_new) else np.zeros((0, 3, bh, bw), np.uint8)
        np.save(vp_old + ".tmp.npy", v); os.replace(vp_old + ".tmp.npy", vp_old)
        # rows last, so a crash before this point leaves the line count (= valid rows) unchanged
        with open(rp_old, "a") as fo:
            for line in open(rp_new):
                if line.strip(): fo.write(line if line.endswith("\n") else line + "\n")
        total_new += n_new
        _log(f"[append] {b}: {n_old:,} + {n_new:,} rows ({'grew memmap' if grown else 'in place'}), "
             f"val images {vi_old.shape[0]} + {nv_new}")
    meta["merged"] = meta.get("merged", []) + [name]
    meta["sources"] = sorted(_row_sources(cache_root))
    json.dump(meta, open(meta_p, "w"), indent=1)
    _log(f"[append] done: +{total_new:,} rows; meta.json updated (sources {meta['sources']}, merged {meta['merged']})")


def check(cache_root, k=4, models="out/models"):
    import torch
    from PIL import Image
    from . import ae as AE
    meta = json.load(open(os.path.join(cache_root, "meta.json")))
    m = AE.load(AE_NAME, os.path.join(models, AE_NAME))
    for b, (bw, bh) in meta["buckets"].items():
        d = os.path.join(cache_root, b)
        rows = [json.loads(l) for l in open(os.path.join(d, "rows.jsonl")) if l.strip()]
        lat = np.load(os.path.join(d, "lat.npy"), mmap_mode="r")
        n = len(rows)
        assert lat.shape[0] >= n, f"{b}: lat rows {lat.shape[0]} < jsonl rows {n}"
        if n == 0: _log(f"[check] {b}: empty"); continue
        idx = np.linspace(0, n - 1, min(k, n)).astype(int)
        z = torch.from_numpy(np.ascontiguousarray(lat[idx])).float().cuda()
        y = ((AE.decode(m, z) + 1) * 127.5).clamp(0, 255).byte().cpu().numpy()
        strip = np.concatenate([y[j].transpose(1, 2, 0) for j in range(len(idx))], axis=1)
        Image.fromarray(strip).save(os.path.join(d, "check.png"))
        by_src = {}
        for r in rows: by_src.setdefault(r["src"], []).append(r["crop"])
        _log(f"[check] {b}: {n:,} rows | " + ", ".join(f"{s}: {len(c)} (mean crop {100*np.mean(c):.1f}%)" for s, c in by_src.items())
             + f" | val {sum(r['val'] for r in rows)} | check.png written")
        for j in idx[:2]:
            r = rows[j]; _log(f"    [{j}] {r['src']} {r['id']} crop {r['crop']} val {r['val']} | short: {r['short'][0][:90]} | long: {r['long'][0][:90]}")


def _pct(xs, q):
    return float(np.percentile(xs, q)) if len(xs) else float("nan")


def check512(cache_root, models="out/models", device="cuda", decode=True, n_sheet=12):
    """Report and contact sheets for a merged cache (any resolution written by the 512 px pipeline):
    rows, people share, bucket shares, caption token lengths and ingest drops per source, plus consistency
    checks; per source a sheet of n_sheet val images (and, with decode, the same rows decoded from their
    latents, which must look identical) with their captions. Writes <cache>/check/{check.txt, check.json,
    <source>_val.jpg, <source>_decoded.jpg, <source>_captions.txt}."""
    from PIL import Image
    from transformers import AutoTokenizer
    meta = json.load(open(os.path.join(cache_root, "meta.json")))
    buckets = {k: tuple(v) for k, v in meta["buckets"].items()}
    out_dir = os.path.join(cache_root, "check"); os.makedirs(out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(os.path.join(models, "t5"))
    lines, problems = [], []
    def say(s=""): lines.append(s); print(s, flush=True)

    per = {}                                  # source -> dict of lists
    val_pos = {}                              # source -> [(bucket, row index, val image index)]
    for b in buckets:
        d = os.path.join(cache_root, b); rp = os.path.join(d, "rows.jsonl")
        if not os.path.exists(rp): continue
        rows = [json.loads(l) for l in open(rp) if l.strip()]
        lat = np.load(os.path.join(d, "lat.npy"), mmap_mode="r")
        vi = np.load(os.path.join(d, "val_images.npy"), mmap_mode="r")
        bw, bh = buckets[b]
        if lat.shape[0] < len(rows): problems.append(f"{b}: lat rows {lat.shape[0]} < jsonl rows {len(rows)}")
        if tuple(lat.shape[1:]) != (LATENT_CH, bh // F, bw // F): problems.append(f"{b}: lat shape {lat.shape}")
        nv = sum(r["val"] for r in rows)
        if vi.shape[0] != nv: problems.append(f"{b}: {vi.shape[0]} val images for {nv} val rows")
        k = 0
        for i, r in enumerate(rows):
            s = r["src"]; p = per.setdefault(s, {"n": 0, "val": 0, "bucket": {}, "people": 0, "crop": [], "long_tok": [],
                                                 "short_tok": [], "short_txt": [], "nlong": [], "bad": 0})
            p["n"] += 1; p["bucket"][b] = p["bucket"].get(b, 0) + 1; p["crop"].append(r["crop"])
            if not r.get("long") or not r.get("short") or len(r.get("long_tok", [])) != len(r["long"]): p["bad"] += 1
            lead = people_lead(r["long"][0]) if r.get("long") else False
            if "ppl" not in r: p["bad"] += 1
            elif s != "flux" and bool(r["ppl"]) != lead: p["ppl_mismatch"] = p.get("ppl_mismatch", 0) + 1
            p["people"] += bool(r.get("ppl", lead))
            p["long_tok"] += [sum(t) for t in r.get("long_tok", [])]; p["nlong"].append(len(r.get("long", [])))
            p["short_txt"] += r.get("short", [])
            if r["val"]:
                p["val"] += 1; val_pos.setdefault(s, []).append((b, i, k)); k += 1
    say(f"cache {cache_root}: res {meta.get('res')}, buckets {meta['buckets']}")
    say(f"weights {meta.get('weights')}")
    if "latent_vs_stats" in meta: say(f"latent mean/std measured vs stats.json: {meta['latent_vs_stats']}")
    tot = sum(p["n"] for p in per.values())
    say(f"rows {tot:,} in total\n")
    hdr = f"{'source':11s} {'rows':>9s} {'val':>5s} {'people':>7s} " + " ".join(f"{b:>6s}" for b in buckets) + f" {'crop':>6s}"
    say(hdr)
    for s, p in sorted(per.items()):
        say(f"{s:11s} {p['n']:9,d} {p['val']:5d} {100*p['people']/max(1,p['n']):6.1f}% " +
            " ".join(f"{100*p['bucket'].get(b,0)/max(1,p['n']):5.1f}%" for b in buckets) + f" {100*np.mean(p['crop']):5.1f}%")
    say(f"{'all':11s} {tot:9,d} {sum(p['val'] for p in per.values()):5d} "
        f"{100*sum(p['people'] for p in per.values())/max(1,tot):6.1f}% " +
        " ".join(f"{100*sum(p['bucket'].get(b,0) for p in per.values())/max(1,tot):5.1f}%" for b in buckets))
    say("people = the row's ppl key (the people rule on the first two sentences of long[0]; false for flux)")
    say("\ncaption tokens (flan-t5-base, no EOS): long = sum of long_tok per caption, short = every short caption")
    say(f"{'source':11s} {'long p10':>8s} {'med':>5s} {'p90':>5s} {'>128':>6s} {'>256':>6s} | {'short p10':>9s} {'med':>5s} {'p90':>5s} {'>48':>6s}")
    for s, p in sorted(per.items()):
        st = [len(x) for x in tok(p["short_txt"], add_special_tokens=False).input_ids] if p["short_txt"] else []
        lt = p["long_tok"]; p["short_tok"] = st
        say(f"{s:11s} {_pct(lt,10):8.0f} {_pct(lt,50):5.0f} {_pct(lt,90):5.0f} {100*np.mean(np.array(lt)>128) if lt else 0:5.1f}% "
            f"{100*np.mean(np.array(lt)>256) if lt else 0:5.1f}% | {_pct(st,10):9.0f} {_pct(st,50):5.0f} {_pct(st,90):5.0f} "
            f"{100*np.mean(np.array(st)>48) if st else 0:5.1f}%")
        if p["bad"]: problems.append(f"{s}: {p['bad']} rows with empty long/short, no ppl, or long_tok not aligned with long")
        if p.get("ppl_mismatch"): problems.append(f"{s}: {p['ppl_mismatch']} rows whose ppl differs from the people rule on long[0]")
    ing = meta.get("ingest") or {}
    if ing:
        say("\ningest (summed over parts): read = items seen; skipped before decode: not_selected (people-first ratio), "
            "no_caption, art, score, people (flux), fetch_error; after decode: aspect, small (needs > "
            f"{MAX_UPSCALE}x upscale in every bucket), decode_error; upscaled = kept with 1 < scale <= {MAX_UPSCALE}")
        for s, g in sorted(ing.items()):
            st = g["stats"]; rd = max(1, st.get("read", 0))
            say(f"{s:11s} rows {g['rows']:,}/{g['target']:,} (short {g['short']:,}) people {g['people']:,} other {g['other']:,} | " +
                ", ".join(f"{k} {v:,}" + (f" ({100*v/rd:.1f}%)" if k != "read" else "") for k, v in sorted(st.items())))
            for r in g.get("rates", []):
                say(f"{'':11s} rates: {r}")
    # contact sheets
    m = None
    if decode:
        import torch
        from . import ae as AE
        m = AE.load(AE_NAME, os.path.join(models, AE_NAME), device=device)
    cell = 256
    for s, vp in sorted(val_pos.items()):
        pick = [vp[int(i)] for i in np.linspace(0, len(vp) - 1, min(n_sheet, len(vp)))]
        cols = 4; rws = math.ceil(len(pick) / cols)
        sheet = Image.new("RGB", (cols * cell, rws * cell), (255, 255, 255))
        sheet_d = Image.new("RGB", (cols * cell, rws * cell), (255, 255, 255)) if m is not None else None
        txt = []; psnr = []
        for n, (b, i, k) in enumerate(pick):
            d = os.path.join(cache_root, b)
            img = np.asarray(np.load(os.path.join(d, "val_images.npy"), mmap_mode="r")[k]).transpose(1, 2, 0)
            th = Image.fromarray(img); th.thumbnail((cell - 4, cell - 4))
            x0, y0 = (n % cols) * cell, (n // cols) * cell
            sheet.paste(th, (x0 + (cell - th.width) // 2, y0 + (cell - th.height) // 2))
            if m is not None:
                z = torch.from_numpy(np.array(np.load(os.path.join(d, "lat.npy"), mmap_mode="r")[i:i + 1])).float().to(device)
                y = ((AE.decode(m, z) + 1) * 127.5).clamp(0, 255).round().byte().cpu().numpy()[0].transpose(1, 2, 0)
                mse = np.mean((y.astype(np.float64) - img.astype(np.float64)) ** 2); psnr.append(10 * np.log10(255 ** 2 / max(mse, 1e-9)))
                td = Image.fromarray(y); td.thumbnail((cell - 4, cell - 4))
                sheet_d.paste(td, (x0 + (cell - td.width) // 2, y0 + (cell - td.height) // 2))
        rows_by_b = {}
        for (b, i, k) in pick: rows_by_b.setdefault(b, set()).add(i)
        got = {}
        for b, want in rows_by_b.items():
            for i, l in enumerate(open(os.path.join(cache_root, b, "rows.jsonl"))):
                if i in want: got[(b, i)] = json.loads(l)
        for n, (b, i, k) in enumerate(pick):
            r = got[(b, i)]
            txt.append(f"[{n + 1}] {b} id {r['id']} {r['w']}x{r['h']} crop {r['crop']}\n  short: {r['short'][0]}\n  long:  {r['long'][0]}\n")
        sheet.save(os.path.join(out_dir, f"{s}_val.jpg"), quality=90)
        if sheet_d is not None:
            sheet_d.save(os.path.join(out_dir, f"{s}_decoded.jpg"), quality=90)
            say(f"[sheet] {s}: AE round trip PSNR of the {len(psnr)} sheet images: mean {np.mean(psnr):.1f} dB, min {np.min(psnr):.1f} dB")
            if np.min(psnr) < 20: problems.append(f"{s}: a decoded latent does not match its val image (PSNR {np.min(psnr):.1f} dB)")
        open(os.path.join(out_dir, f"{s}_captions.txt"), "w").write("\n".join(txt))
    say("\nproblems: " + ("; ".join(problems) if problems else "none"))
    open(os.path.join(out_dir, "check.txt"), "w").write("\n".join(lines) + "\n")
    json.dump({s: {k: v for k, v in p.items() if k not in ("crop", "long_tok", "short_tok", "short_txt", "nlong")} |
                  {"long_tok_median": _pct(p["long_tok"], 50), "short_tok_median": _pct(p["short_tok"], 50)}
               for s, p in per.items()} | {"problems": problems}, open(os.path.join(out_dir, "check.json"), "w"), indent=1)
    return problems


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=sorted({*SOURCES, *SOURCES_V2, "merge", "check"}))
    ap.add_argument("--cache", default="out/cache/run1")
    ap.add_argument("--res", type=int, default=256, choices=sorted(RES_BUCKETS), help="256 = the 256 px run's ingest, unchanged")
    ap.add_argument("--limit", type=int, default=0, help="rows per source (smoke tests)")
    ap.add_argument("--target", type=int, default=0, help="rows to keep (flux at 256: default 1,200,000; 512: the mix targets)")
    ap.add_argument("--capacity", type=int, default=0, help="memmap capacity per bucket for this source")
    ap.add_argument("--workers", type=int, default=0, help="decode processes (256: threads)")
    ap.add_argument("--batch", type=int, default=0, help="AE batch (default 64 at 256, 16 at 512: ~9 GB of VRAM; 32: ~18 GB)")
    ap.add_argument("--ae-dtype", default="fp32", choices=("fp32", "bf16"), help="fp32 = fp32 weights under bf16 autocast, as at 256")
    ap.add_argument("--remove-src", action="store_true")
    ap.add_argument("--append", default=None, help="merge: append this sub-cache (e.g. src_pexels2) to an already merged cache")
    ap.add_argument("--headroom", type=int, default=0, help="merge --append: extra free rows when a memmap must be grown")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--exclude", default="", help="merge: comma-separated sub-caches to leave alone (still being written)")
    # the 512 px pipeline
    ap.add_argument("--part", type=_part, default=(0, 1), help="i/n: this process takes shards i, i+n, ... and 1/n of the target")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--models", default="out/models", help="holds flux2/ (AE) and t5/ (tokenizer)")
    ap.add_argument("--shards-dir", default=None, help="read shards from this directory instead of downloading them")
    ap.add_argument("--keep-shards", action="store_true", help="do not delete shards after use")
    ap.add_argument("--tmp", default=None, help="download directory (default <cache>/_dl)")
    ap.add_argument("--aux", default=None, help="caption and metadata files shared by all parts (default <cache>/_aux)")
    ap.add_argument("--prefetch", type=int, default=3, help="shards downloaded ahead, concurrently")
    ap.add_argument("--chunk", type=int, default=1024, help="items per decode chunk (= checkpoint interval)")
    ap.add_argument("--group", type=int, default=0, help="shards per caption join (default: the source's)")
    ap.add_argument("--threads", type=int, default=4, help="pyarrow / torch CPU threads in the main process")
    ap.add_argument("--stats", default=None, help="merge --res 512: the pretrained model's stats.json, copied as is")
    ap.add_argument("--no-decode", action="store_true", help="check: skip the AE decode sheets (no GPU)")
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    v2 = a.cmd in ("megalith", "ccby", "openimages") or (a.res != 256 and a.cmd in SOURCES_V2)
    if a.res != 256 and a.cmd == "pexels2":
        raise SystemExit("at --res 512 `pexels` reads the gated HF tars (what pexels2 read at 256)")
    if v2:
        a.workers = a.workers or 16; a.batch = a.batch or (16 if a.res >= 512 else 64)
        a.cache = os.path.abspath(a.cache); a.models = os.path.abspath(a.models)
        for k in ("shards_dir", "tmp", "aux"):
            if getattr(a, k): setattr(a, k, os.path.abspath(getattr(a, k)))
        run_source(a.cmd, a)
    elif a.cmd == "merge":
        if a.append: append_subcache(a.cache, a.append, a.headroom, a.force)
        else: merge(a.cache, a.remove_src, exclude=[x for x in a.exclude.split(",") if x], res=a.res, stats_file=a.stats)
    elif a.cmd == "check":
        if a.res != 256 or "res" in json.load(open(os.path.join(a.cache, "meta.json"))):
            sys.exit(1 if check512(a.cache, a.models, a.device, decode=not a.no_decode) else 0)
        check(a.cache)
    else:                                       # the 256 px run's sources, as they were
        a.batch = a.batch or 64; a.target = a.target or 1_200_000
        if a.cmd == "coco":
            ingest_coco(a.cache, a.limit, a.capacity or (a.limit + 64 if a.limit else 130_000), a.workers or 24, a.batch)
        elif a.cmd == "pexels":
            ingest_pexels(a.cache, a.limit, a.capacity or (a.limit + 64 if a.limit else 600_000), a.workers or 32, a.batch, a.res)
        elif a.cmd == "pexels2":
            ingest_pexels2(a.cache, a.limit, a.capacity or (a.limit + 64 if a.limit else 2_300_000), a.workers or 24, a.batch)
        elif a.cmd == "flux":
            ingest_flux(a.cache, a.limit, a.target, a.capacity or ((a.limit or a.target) + 5064), a.workers or 24, a.batch)
