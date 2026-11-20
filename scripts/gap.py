"""The train / held-out gap of a snapshot: the fixed-input loss (per-sample MSE, the trainer's validation) on the two
matched sets of scripts/gapset.py, held-out rows and training rows with the same sources, buckets and timesteps.

    python scripts/gap.py --gapset D --cache C --ckpt out/runs/R/ema_0013000.safetensors [--step 0]

Appends {"step", "val": {"loss", "t": [ten noise bins]}, "train": {...}, "gap": val / train - 1} to <run dir>/gap.jsonl.
What to read: the change of "gap" from the first snapshot on. Its level at one snapshot also holds the difference in
difficulty between the two sets of images. --cache needs only meta.json, stats.json and rows.jsonl (the latents come
from the gapset). --step overrides the step stored in the snapshot (the 256 px weights carry their own).
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from tinydit import ae as AE, flow                                  # noqa: E402


class _Lat:
    """One bucket's rows of a gapset, addressed by their cache index as BucketCache.fixed_val_batches does."""
    def __init__(self, ids, arr): self.pos = {int(i): k for k, i in enumerate(ids)}; self.arr = arr
    def __getitem__(self, ids): return self.arr[[self.pos[int(i)] for i in ids]]


@torch.no_grad()
def main():
    from tinydit.data import BucketCache
    from tinydit.sample import load_model
    p = argparse.ArgumentParser()
    p.add_argument("--gapset", required=True); p.add_argument("--cache", required=True); p.add_argument("--models", default="out/models")
    p.add_argument("--ckpt", required=True); p.add_argument("--run-dir", default=None); p.add_argument("--step", type=int, default=None)
    p.add_argument("--rows", default=None, help="write one line per row (set, source, people, t, loss) to this file; gap.jsonl is left alone")
    p.add_argument("--fp32", action="store_true", help="score in float32 instead of bf16 autocast")
    a = p.parse_args()
    run = a.run_dir or os.path.dirname(os.path.abspath(a.ckpt))
    cfg = json.load(open(os.path.join(run, "meta.json")))["config"]
    C = BucketCache(a.cache, "cuda", models=a.models)
    model, step = load_model(a.ckpt, AE.SPECS[cfg["ae"]]["ch"], cfg["config"], device=C.dev, pos_scale=cfg.get("pos_scale"))
    items = json.load(open(os.path.join(a.gapset, "items.json"))); Z = np.load(os.path.join(a.gapset, "lat.npz"))
    rec = {"step": step if a.step is None else a.step, "ckpt": os.path.basename(a.ckpt)}; rows = []
    for name in ("val", "train"):
        C.lat = {b: _Lat(Z[f"{name}:{b}:i"], Z[f"{name}:{b}"]) for b in C.names if f"{name}:{b}" in Z}
        acc = torch.zeros(2, 11, device=C.dev)                    # [sum | count] x [all, ten noise bins]
        for ch, z, e, t, ctx, msk in C.fixed_val_batches(items[name]):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=not a.fp32):
                per = flow.loss(model, z, ctx, msk, t=t, e=e, w_cos=0, w_disp=0)[2].float()
            rows += [{"step": rec["step"], "set": name, "src": x["src"], "ppl": bool(x["ppl"]), "b": x["b"], "t": x["t"], "loss": round(v, 5)}
                     for x, v in zip(ch, per.tolist())]
            slots = torch.tensor([[0, 1 + min(int(x["t"] * 10), 9)] for x in ch], device=C.dev).flatten()
            acc[0].index_add_(0, slots, per.repeat_interleave(2)); acc[1].index_add_(0, slots, torch.ones(slots.numel(), device=C.dev))
        m = (acc[0] / acc[1]).tolist()
        rec[name] = {"loss": round(m[0], 5), "t": [round(v, 5) for v in m[1:]], "n": int(acc[1, 0].item())}
    rec["gap"] = round(rec["val"]["loss"] / rec["train"]["loss"] - 1, 5)
    if a.rows:
        with open(a.rows, "w") as f: f.write("".join(json.dumps(r) + "\n" for r in rows))
        print(f"  rows step {rec['step']}: held-out {rec['val']['loss']} train {rec['train']['loss']} -> {a.rows}", flush=True); return
    with open(os.path.join(run, "gap.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")
    print(f"  gap step {rec['step']}: held-out {rec['val']['loss']} train {rec['train']['loss']} gap {100 * rec['gap']:+.2f}%", flush=True)


if __name__ == "__main__":
    main()
