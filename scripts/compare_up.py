"""After scripts/baseline_up.py: more pairs to look at, and scores that see full-size detail.

    python scripts/compare_up.py --base out/runs/r_base256up --run-dir out/runs/r --final out/runs/r/ema_0065000.safetensors \
        --cache out/cache/c512 [--n 64] [--only step2000]

Reads the enlarged low-resolution images baseline_up.py saved (<base>/images, rows.jsonl), regenerates --final at full
shape exactly as subset_fd.py does, and writes into <base>:
  cmp/up_<file>.jpg, cmp/final_<file>.jpg, cmp.json   --n pairs, half with people and half without, drawn with a fixed
                                                       seed from all rows before any image is looked at
  scores_crop.json   FID and FD-DINOv2 on four 224 px crops per image at native pixels (the same boxes in an image and
                     in its reference), so nothing is shrunk before the feature extractor: "ref_updown" (the references
                     shrunk to half and enlarged back: blur alone), "up" (the enlarged samples), "final"
With --only NAME nothing above is rewritten: the snapshot given as --final is scored on the same crops and the result
goes to scores_crop_NAME.json (another snapshot of the same run on the same scale).
"""
import argparse, json, os, random, sys
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from tinydit import ae as AE, metrics
from tinydit.data import BucketCache
from tinydit.sample import generate, decode_chunked, load_model
from baseline_up import resize


def crops(img, s=224):
    """(3,H,W) -> four (3,s,s) crops centred on the quarter points, moved inside the frame where it is short."""
    _, H, W = img.shape
    ys = [max(0, min(H - s, round(H * f) - s // 2)) for f in (0.25, 0.75)]
    xs = [max(0, min(W - s, round(W * f) - s // 2)) for f in (0.25, 0.75)]
    return [img[:, y:y + s, x:x + s] for y in ys for x in xs]


def feats(imgs):
    x = np.stack([c for im in imgs for c in crops(im)])
    return metrics._inception_feats(x, "cuda"), metrics._dino_feats(x, "cuda")


def three(g, r, ppl):
    sets = {"all": list(range(len(ppl))), "ppl": [i for i, f in enumerate(ppl) if f], "noppl": [i for i, f in enumerate(ppl) if not f]}
    rec = {"n": {}, "fid": {}, "fd_dino": {}}
    for name, ids in sets.items():
        k = np.array([4 * i + j for i in ids for j in range(4)])
        rec["n"][name] = len(k); rec["fid"][name] = round(float(metrics._frechet(g[0][k], r[0][k])), 3)
        rec["fd_dino"][name] = round(float(metrics._frechet(g[1][k], r[1][k])), 3)
    return rec


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True); p.add_argument("--run-dir", required=True); p.add_argument("--final", required=True)
    p.add_argument("--cache", required=True); p.add_argument("--models", default="out/models")
    p.add_argument("--metric-models", default=metrics.MODELS); p.add_argument("--n", type=int, default=64)
    p.add_argument("--only", default="")
    a = p.parse_args()
    cfg = json.load(open(os.path.join(a.run_dir, "meta.json")))["config"]
    EP = [tuple(x) for x in json.load(open(os.path.join(a.run_dir, "eval_prompts.json")))["fid"]]
    metrics.MODELS = a.metric_models
    C = BucketCache(a.cache, "cuda", models=a.models)
    lat_ch = AE.SPECS[cfg["ae"]]["ch"]; shift = cfg.get("sample_shift") or cfg["shift"]; null_ctx, null_msk = C.null()
    rows = [json.loads(l) for l in open(os.path.join(a.base, "rows.jsonl"))]
    plan, ref, src = [], [], []
    for b in C.names:
        vi = C.val_images(b)
        if vi is None or len(vi) == 0: continue
        vp = [(c, j) for bb, c, j in EP if bb == b and j < len(vi)]
        if not vp: continue
        plan.append((b, vp)); ref += [np.asarray(vi[j]) for _, j in vp]
        src += [C.rows[b][int(C.val_idx[b][j])].get("src", "") for _, j in vp]
    assert [(r["bucket"], r["j"]) for r in rows] == [(b, int(j)) for b, vp in plan for _, j in vp]
    ppl = [r["ppl"] for r in rows]

    rng = random.Random(1); h = a.n // 2                 # the pairs to show: fixed before anything is generated here
    pick = sorted(rng.sample([i for i, f in enumerate(ppl) if not f], h)) + sorted(rng.sample([i for i, f in enumerate(ppl) if f], h))

    up = [np.asarray(Image.open(os.path.join(a.base, "images", r["file"])).convert("RGB")).transpose(2, 0, 1) for r in rows]
    assert all(u.shape == r.shape for u, r in zip(up, ref))
    aem = AE.load(cfg["ae"], os.path.join(a.models, cfg["ae"]), C.dev)
    model, fstep = load_model(a.final, lat_ch, cfg["config"], device=C.dev, pos_scale=cfg.get("pos_scale"))
    fin = []
    for b, vp in plan:
        ctx, msk = C.text_for([c for c, _ in vp]); W, H = C.buckets[b]
        z = generate(model, ctx, msk, null_ctx, null_msk, lat_ch, H // 8, W // 8, cfg["eval_steps"], cfg["cfg"], 777, shift, C.dev)
        fin += list(decode_chunked(aem, z, C.mean, C.std)); print(f"  final {b}: {len(vp)}", flush=True)
    del model; torch.cuda.empty_cache()

    if a.only:
        S = {"crop": 224, "per_image": 4, "final": {"step": fstep, **three(feats(fin), feats(ref), ppl)}}
        print("final", json.dumps(S["final"]), flush=True)
        json.dump(S, open(os.path.join(a.base, f"scores_crop_{a.only}.json"), "w"), indent=1); metrics.unload(); return

    os.makedirs(os.path.join(a.base, "cmp"), exist_ok=True); out = []
    for i in pick:
        stem = rows[i]["file"][:-4]
        for tag, im in (("up", up[i]), ("final", fin[i])):
            Image.fromarray(np.ascontiguousarray(im.transpose(1, 2, 0))).save(os.path.join(a.base, "cmp", f"{tag}_{stem}.jpg"), quality=92, subsampling=0)
        out.append({"id": stem, "ppl": ppl[i], "src": src[i], "w": int(up[i].shape[2]), "h": int(up[i].shape[1]), "caption": rows[i]["caption"]})
    json.dump({"final_step": fstep, "seed": 1, "pairs": out}, open(os.path.join(a.base, "cmp.json"), "w"), indent=1)
    print(f"{len(out)} pairs saved", flush=True)

    fr = feats(ref); S = {"crop": 224, "per_image": 4}
    S["ref_updown"] = three(feats([resize(resize(r, r.shape[2] // 2, r.shape[1] // 2), r.shape[2], r.shape[1]) for r in ref]), fr, ppl)
    print("ref_updown", json.dumps(S["ref_updown"]), flush=True)
    S["up"] = three(feats(up), fr, ppl); print("up", json.dumps(S["up"]), flush=True)
    S["final"] = {"step": fstep, **three(feats(fin), fr, ppl)}; print("final", json.dumps(S["final"]), flush=True)
    json.dump(S, open(os.path.join(a.base, "scores_crop.json"), "w"), indent=1)
    metrics.unload()


if __name__ == "__main__":
    main()
