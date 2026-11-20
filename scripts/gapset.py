"""A matched pair of fixed-input sets for measuring a run's train / held-out gap.

For every item of the run's val_set.json (a held-out row with a fixed caption, noise seed and timestep) one training
row of the same source and bucket is drawn. It gets the item's timestep and caption kind (long or short), and its own
caption and noise seed by fixed_val's rule. Both sets go to <out>/ with their latents, so the loss can be measured on a
machine that does not hold the cache:

    python scripts/gapset.py --cache C --val-set out/runs/R/val_set.json --out out/gapset

Writes items.json ({"val": [...], "train": [...]}, fixed_val's fields) and lat.npz: per set and bucket the rows' cache
indices ("<set>:<bucket>:i", sorted) and their latents ("<set>:<bucket>"). Needs no GPU. Read by scripts/gap.py.
"""
from __future__ import annotations
import argparse, json, os, sys, zlib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--val-set", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="out/models"); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    from tinydit.data import BucketCache
    C = BucketCache(a.cache, "cpu", models=a.models)
    val = json.load(open(a.val_set)); rng = np.random.default_rng(a.seed)
    mode = "sentences" if C.has_tok else "tail"
    train, used = [], set()
    for x in val:
        cand = C.train_idx[x["b"]][x["src"]]
        for _ in range(100):                                   # without repeats
            i = int(cand[int(rng.integers(len(cand)))])
            if (x["b"], i) not in used: break
        used.add((x["b"], i)); r = C.rows[x["b"]][i]
        h = zlib.crc32(f"{r['src']}/{r.get('id', i)}".encode()); rr = np.random.default_rng(h)
        rr.random()                                            # fixed_val's caption-kind coin: the paired item's kind is used instead
        lg = bool(x["long"] and r.get("long"))
        train.append({"b": x["b"], "i": i, "id": r.get("id", i), "src": r["src"], "ppl": r.get("ppl"), "long": lg, "seed": h, "t": x["t"],
                      "cap": C._long(r, rr, mode) if lg else str(rr.choice(r["short"]))})
    os.makedirs(a.out, exist_ok=True); arrs = {}
    for name, items in (("val", val), ("train", train)):
        by = {}
        for it in items: by.setdefault(it["b"], []).append(it["i"])
        for b, ids in by.items():
            ids = sorted(ids); arrs[f"{name}:{b}:i"] = np.array(ids, dtype=np.int64); arrs[f"{name}:{b}"] = np.ascontiguousarray(C.lat[b][ids])
    np.savez(os.path.join(a.out, "lat.npz"), **arrs)
    json.dump({"val": val, "train": train}, open(os.path.join(a.out, "items.json"), "w"), ensure_ascii=False)
    src = {}
    for it in train: src[it["src"]] = src.get(it["src"], 0) + 1
    print(f"{len(val)} held-out and {len(train)} training items -> {a.out} ({os.path.getsize(os.path.join(a.out, 'lat.npz')) / 1e6:.0f} MB); training items by source: {src}")


if __name__ == "__main__":
    main()
