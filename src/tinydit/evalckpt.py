"""The full evaluation of a run (sample grids, CLIP, PickScore, HPSv2, FID and FD-DINOv2 on all held-out rows and on
the people rows, object accuracy, person rate) for a saved EMA snapshot, on its own, so a DDP run's snapshots can be
scored on another machine while its GPUs keep training (a one-GPU run can also call score() in its loop):

    python -m tinydit.evalckpt --ckpt out/runs/r/ema_0013000.safetensors --cache out/cache/c512 [--out DIR] [--no-fid]

The prompts and FID references are the run's frozen eval_prompts.json and the sampler settings, novel prompts and
model config come from its meta.json, both read from the snapshot's directory (--run-dir to point elsewhere). Writes
<out>/evals/<step>.png and <out>/evals/<step>/ and appends one line to <out>/scores.jsonl (keys in notes/RUNFILES.md;
out defaults to the run directory). The cache needs meta.json, stats.json and each bucket's rows.jsonl and
val_images.npy; the latents (lat.npy) are not read.
"""
from __future__ import annotations
import argparse, json, os
import numpy as np, torch
from . import ae as AE
from .sample import generate, decode_chunked, render_sections, write_eval_assets


@torch.no_grad()
def evaluate(model, C, aem, EP, novel, out, step, lat_ch, eval_steps, cfg, shift, do_fid):
    """model: the EMA weights in eval mode. -> {metric: value, "n": {score group: images}}; grids land in <out>/evals/."""
    from . import metrics
    null_ctx, null_msk = C.null()

    def gen_images(prompts, shape_wh, seed):
        ctx, msk = C.text_for(prompts)
        W, H = shape_wh
        z = generate(model, ctx, msk, null_ctx, null_msk, lat_ch, H // 8, W // 8, eval_steps, cfg, seed, shift, C.dev)
        return decode_chunked(aem, z, C.mean, C.std)

    rec, secs = {}, []
    # UNSEEN: held-out captions, 4 per bucket, in their own bucket shape
    vp = EP["grid"]                                     # frozen for the whole run (eval_prompts.json)
    unseen_imgs, unseen_txt = [], []
    for b in C.names:
        ps = [c for bb, c, _ in vp if bb == b]
        if not ps: continue
        img = gen_images(ps, tuple(C.buckets[b]), 1234)
        sc = metrics.clip_score(img, ps)
        secs.append((f"UNSEEN {b.replace('_', ':')} · held-out captions ({C.buckets[b][0]}x{C.buckets[b][1]})", ps, img, sc, sc))
        unseen_imgs += list(img); unseen_txt += ps
    # NOVEL: hand-written prompts, square
    if novel:
        img = gen_images(novel, (C.res, C.res), 4321); sc = metrics.clip_score(img, novel)
        secs.append((f"NOVEL · hand-written prompts", novel[:12], img[:12], sc[:12], sc))
    render_sections(secs, os.path.join(out, "evals", f"{step}.png"), step, cfg, eval_steps)
    write_eval_assets(secs, os.path.join(out, "evals"), step, cfg, eval_steps)
    idx = sorted(int(f[:-4]) for f in os.listdir(os.path.join(out, "evals")) if f.endswith(".png") and f[:-4].isdigit())
    json.dump(idx, open(os.path.join(out, "evals", "index.json"), "w"))
    def per_shape(fn, imgs, txt):
        out_ = []
        by = {}
        for i, im in enumerate(imgs): by.setdefault(im.shape, []).append(i)
        for ids in by.values():
            sc = fn(np.stack([imgs[i] for i in ids]), [txt[i] for i in ids]); out_ += sc
        return float(np.mean(out_))
    rec["n"] = {"unseen": len(unseen_txt), "novel": len(novel or [])}     # images behind each score (not a score itself)
    rec["clip_unseen"] = per_shape(metrics.clip_score, unseen_imgs, unseen_txt)
    if novel: rec["clip_novel"] = float(np.mean(sc))
    for name, fn in (("pickscore", metrics.pickscore), ("hpsv2", metrics.hpsv2)):
        try:
            rec[f"{name}_unseen"] = per_shape(fn, unseen_imgs, unseen_txt)
            if novel: rec[f"{name}_novel"] = float(np.mean(fn(img, novel)))
        except Exception as ex: print(f"  ({name} skipped: {str(ex)[:80]})", flush=True)
    if do_fid:
        try:
            gen, ref, ppl = [], [], []
            for b in C.names:
                vi = C.val_images(b)
                if vi is None or len(vi) == 0: continue
                vp_b = [(c, j) for bb, c, j in EP["fid"] if bb == b and j < len(vi)]
                if not vp_b: continue
                img = gen_images([c for c, _ in vp_b], tuple(C.buckets[b]), 777)
                gen += list(img); ref += [np.asarray(vi[j]) for _, j in vp_b]
                ppl += [bool(C.rows[b][int(C.val_idx[b][j])].get("ppl")) for _, j in vp_b]
            rec["fid"], rec["fd_dino"] = metrics.frechet(gen, ref); rec["n"]["fid"] = len(gen)
            if C.has_ppl and sum(ppl) > 1:   # the people rows: their own FID, and how often a person is drawn at all
                ip = [i for i, f in enumerate(ppl) if f]
                rec["fid_ppl"], rec["fd_dino_ppl"] = metrics.frechet([gen[i] for i in ip], [ref[i] for i in ip])
                rec["person_rate"], _ = metrics.object_accuracy([gen[i] for i in ip], ["person"] * len(ip)); rec["n"]["ppl"] = len(ip)
            op = metrics.object_prompts(4)
            img = gen_images([q for q, _ in op], (C.res, C.res), 99)
            rec["obj_acc"], _ = metrics.object_accuracy(img, [c for _, c in op]); rec["n"]["obj"] = len(op)
        except Exception as ex: print(f"  (fid/obj skipped: {str(ex)[:100]})", flush=True)
    metrics.unload()
    return rec


# scores.jsonl names for evaluate()'s keys; the novel-prompt variants and anything else keep their own names
SCORE_KEYS = {"clip_unseen": "clip", "pickscore_unseen": "pickscore", "hpsv2_unseen": "hps", "hpsv2_novel": "hps_novel"}


def score(model, C, aem, EP, novel, out, step, seen, lat_ch, eval_steps, cfg, shift, do_fid, extra=None):
    """evaluate() and one line in <out>/scores.jsonl. -> that line."""
    rec = evaluate(model, C, aem, EP, novel, out, step, lat_ch, eval_steps, cfg, shift, do_fid)
    line = {"step": step, "seen": seen, **{SCORE_KEYS.get(k, k): v for k, v in rec.items()}, **(extra or {})}
    with open(os.path.join(out, "scores.jsonl"), "a") as f: f.write(json.dumps(line) + "\n")
    return line


def main():
    from . import metrics
    from .data import BucketCache
    from .sample import load_model
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="ema_<step>.safetensors (or a ckpt_last.pt: its EMA)")
    p.add_argument("--cache", required=True); p.add_argument("--models", default="out/models")
    p.add_argument("--metric-models", default=metrics.MODELS, help="CLIP, PickScore, HPSv2, Inception, DINOv2, detector")
    p.add_argument("--run-dir", default=None, help="the run's directory (meta.json, eval_prompts.json); default: the ckpt's")
    p.add_argument("--out", default=None, help="where evals/ and scores.jsonl go; default: the run directory")
    p.add_argument("--no-fid", action="store_true", help="skip FID, FD-DINOv2 and object accuracy")
    a = p.parse_args()
    run = a.run_dir or os.path.dirname(os.path.abspath(a.ckpt)); out = a.out or run
    os.makedirs(os.path.join(out, "evals"), exist_ok=True)
    cfg = json.load(open(os.path.join(run, "meta.json")))["config"]
    EP = {k: [tuple(x) for x in v] for k, v in json.load(open(os.path.join(run, "eval_prompts.json"))).items() if k in ("grid", "fid")}
    novel = [l.strip() for l in open(cfg["novel"]) if l.strip()] if os.path.exists(cfg["novel"]) else []
    metrics.MODELS = a.metric_models
    C = BucketCache(a.cache, "cuda", models=a.models)
    lat_ch = AE.SPECS[cfg["ae"]]["ch"]
    model, step = load_model(a.ckpt, lat_ch, cfg["config"], device=C.dev, pos_scale=cfg.get("pos_scale"))
    seen = _seen(a.ckpt, step, run)
    aem = AE.load(cfg["ae"], os.path.join(a.models, cfg["ae"]), C.dev)
    line = score(model, C, aem, EP, novel, out, step, seen, lat_ch, cfg["eval_steps"], cfg["cfg"], cfg.get("sample_shift") or cfg["shift"],
                 do_fid=not a.no_fid, extra={"ckpt": os.path.basename(a.ckpt)})
    print("  " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in line.items()), flush=True)


def _seen(ckpt, step, run):
    """Images trained on: the snapshot's own count, else step x the run's global batch."""
    if ckpt.endswith(".safetensors"):
        from safetensors import safe_open
        with safe_open(ckpt, "pt") as f: md = f.metadata() or {}
        if "seen" in md: return int(md["seen"])
    meta = json.load(open(os.path.join(run, "meta.json")))
    return step * meta.get("global_bs", meta["config"]["bs"])


if __name__ == "__main__":
    main()
