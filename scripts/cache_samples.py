"""Draw training rows from a latent cache and decode them, for a dataset viewer.

Each source gets its exact share of meta.json "weights" (the training mix); rows are uniformly random within a source
across its buckets, never from the held-out (val) rows. Each image is the row's latent decoded by the AE,
so it is exactly what the model trains on.

    python scripts/cache_samples.py --cache out/cache/run512 --n 300 --seed 0 --out out/viewer

Writes <out>/NNN.jpg (quality 88) and <out>/samples.json: per sample src, id, bucket, w, h (bucket size),
crop, ppl, long, long_tok, short, file.
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="out/models", help="holds flux2/ (the AE)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    import torch
    from PIL import Image
    from tinydit import ae as AE

    meta = json.load(open(os.path.join(a.cache, "meta.json")))
    buckets = {k: tuple(v) for k, v in meta["buckets"].items()}
    rows, by_src = {}, {}                       # by_src: source -> [(bucket, row index)] of training rows
    for b in buckets:
        p = os.path.join(a.cache, b, "rows.jsonl")
        if not os.path.exists(p): continue
        rows[b] = [json.loads(l) for l in open(p) if l.strip()]
        for i, r in enumerate(rows[b]):
            if not r["val"]: by_src.setdefault(r["src"], []).append((b, i))
    w = meta.get("weights") or {s: 1.0 for s in by_src}
    srcs = [s for s in by_src if w.get(s, 0) > 0]
    p = np.array([w[s] for s in srcs], dtype=np.float64); p /= p.sum()
    rng = np.random.default_rng(a.seed)
    q = np.floor(p * a.n).astype(int)           # exact shares: the largest remainders take the rows left over
    for k in np.argsort(-(p * a.n - q))[:a.n - int(q.sum())]: q[k] += 1
    draw = rng.permutation(np.repeat(np.arange(len(srcs)), q))
    picks, seen = [], set()
    for k in draw:
        cand = by_src[srcs[k]]
        for _ in range(100):                    # without repeats
            b, i = cand[int(rng.integers(len(cand)))]
            if (b, i) not in seen: break
        seen.add((b, i)); picks.append((b, i))

    os.makedirs(a.out, exist_ok=True)
    m = AE.load("flux2", os.path.join(a.models, "flux2"), device=a.device)
    out = [None] * len(picks)
    order = {}
    for n, (b, i) in enumerate(picks): order.setdefault(b, []).append((n, i))
    for b, lst in order.items():
        lat = np.load(os.path.join(a.cache, b, "lat.npy"), mmap_mode="r")
        for c0 in range(0, len(lst), a.batch):
            part = lst[c0:c0 + a.batch]
            z = torch.from_numpy(np.array(lat[[i for _, i in part]])).float().to(a.device)
            y = ((AE.decode(m, z) + 1) * 127.5).clamp(0, 255).round().byte().cpu().numpy()
            for (n, i), img in zip(part, y):
                fn = f"{n:03d}.jpg"
                Image.fromarray(img.transpose(1, 2, 0)).save(os.path.join(a.out, fn), quality=88)
                r = rows[b][i]
                out[n] = {"file": fn, "src": r["src"], "id": r["id"], "bucket": b, "w": buckets[b][0], "h": buckets[b][1],
                          "crop": r["crop"], "ppl": r.get("ppl"), "long": r["long"], "long_tok": r.get("long_tok"),
                          "short": r["short"]}
    json.dump(out, open(os.path.join(a.out, "samples.json"), "w"), ensure_ascii=False, indent=1)
    cnt = {}
    for s in out: cnt[s["src"]] = cnt.get(s["src"], 0) + 1
    print(f"{len(out)} samples -> {a.out}: " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())), flush=True)


if __name__ == "__main__":
    main()
