"""FID and FD-DINOv2 of an EMA snapshot on the held-out rows, split by the people flag: all rows, rows with people,
rows without. The images are generated exactly as tinydit.evalckpt generates them (same prompts, shapes and seed), so
"all" and "ppl" repeat the numbers in scores.jsonl and "noppl" is the third that file does not have.

    python scripts/subset_fd.py --ckpt out/runs/r/ema_0013000.safetensors --cache out/cache/c512 [--run-dir R] [--step N]

Appends {"step", "ckpt", "n": {...}, "fid": {...}, "fd_dino": {...}} to <run dir>/subset_fd.jsonl.
"""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from tinydit import ae as AE, metrics
from tinydit.data import BucketCache
from tinydit.sample import generate, decode_chunked, load_model


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--cache", required=True); p.add_argument("--models", default="out/models")
    p.add_argument("--metric-models", default=metrics.MODELS); p.add_argument("--run-dir", default=None)
    p.add_argument("--step", type=int, default=None, help="the step to record (the 256 px weights carry their own)")
    a = p.parse_args()
    run = a.run_dir or os.path.dirname(os.path.abspath(a.ckpt))
    cfg = json.load(open(os.path.join(run, "meta.json")))["config"]
    EP = [tuple(x) for x in json.load(open(os.path.join(run, "eval_prompts.json")))["fid"]]
    metrics.MODELS = a.metric_models
    C = BucketCache(a.cache, "cuda", models=a.models)
    lat_ch = AE.SPECS[cfg["ae"]]["ch"]
    model, step = load_model(a.ckpt, lat_ch, cfg["config"], device=C.dev, pos_scale=cfg.get("pos_scale"))
    aem = AE.load(cfg["ae"], os.path.join(a.models, cfg["ae"]), C.dev)
    shift = cfg.get("sample_shift") or cfg["shift"]; null_ctx, null_msk = C.null()
    gen, ref, ppl = [], [], []
    for b in C.names:                                   # as evalckpt.evaluate: one call per bucket, seed 777
        vi = C.val_images(b)
        if vi is None or len(vi) == 0: continue
        vp = [(c, j) for bb, c, j in EP if bb == b and j < len(vi)]
        if not vp: continue
        ctx, msk = C.text_for([c for c, _ in vp]); W, H = C.buckets[b]
        z = generate(model, ctx, msk, null_ctx, null_msk, lat_ch, H // 8, W // 8, cfg["eval_steps"], cfg["cfg"], 777, shift, C.dev)
        gen += list(decode_chunked(aem, z, C.mean, C.std)); ref += [np.asarray(vi[j]) for _, j in vp]
        ppl += [bool(C.rows[b][int(C.val_idx[b][j])].get("ppl")) for _, j in vp]
    rec = {"step": step if a.step is None else a.step, "ckpt": os.path.basename(a.ckpt), "n": {}, "fid": {}, "fd_dino": {}}
    sets = {"all": list(range(len(gen))), "ppl": [i for i, f in enumerate(ppl) if f], "noppl": [i for i, f in enumerate(ppl) if not f]}
    for name, ids in sets.items():
        f, d = metrics.frechet([gen[i] for i in ids], [ref[i] for i in ids])
        rec["n"][name] = len(ids); rec["fid"][name] = round(float(f), 3); rec["fd_dino"][name] = round(float(d), 3)
    with open(os.path.join(run, "subset_fd.jsonl"), "a") as fh: fh.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
