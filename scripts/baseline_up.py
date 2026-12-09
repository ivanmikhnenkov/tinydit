"""The fair "before" of a higher-resolution fine-tune: the low-resolution weights sampled at half of each held-out row's
shape, decoded, and enlarged 2x in pixels (bicubic) to the reference's shape, then scored like scripts/subset_fd.py
(same captions, references and scorer; FID and FD-DINOv2 on all, people and no-people rows).

    python scripts/baseline_up.py --ckpt out/models/tinydit256/model.safetensors --run-dir out/runs/r \
        --cache out/cache/c512 --out out/runs/r_base256up [--final out/runs/r/ema_0065000.safetensors]

Writes into --out:
  images/<bucket>_<j>.png   the enlarged images, one per held-out pair
  rows.jsonl                {"file", "bucket", "j", "ppl", "caption"} per image
  scores.json               "ref_updown": the references shrunk to half and enlarged back, against the originals (how
                            much of the full-size detail the scorer can see); "up": the enlarged low-resolution samples;
                            "final": --final generated at full shape exactly as subset_fd.py does (repeats its numbers)
  pairs/, pairs.png         with --final: 8 square rows (4 with people, 4 without, drawn with a fixed seed before any
                            image exists), the enlarged sample next to the full-size one
"""
import argparse, json, os, random, sys, textwrap
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from tinydit import ae as AE, metrics
from tinydit.data import BucketCache
from tinydit.sample import generate, decode_chunked, load_model, FONT, FONT_B


def resize(img, w, h):
    """(3,H,W) uint8 -> (3,h,w) uint8, bicubic (Pillow: antialiased when shrinking)."""
    return np.asarray(Image.fromarray(np.ascontiguousarray(img.transpose(1, 2, 0))).resize((w, h), Image.BICUBIC)).transpose(2, 0, 1)


def three(gen, ref, ppl):
    sets = {"all": list(range(len(gen))), "ppl": [i for i, f in enumerate(ppl) if f], "noppl": [i for i, f in enumerate(ppl) if not f]}
    rec = {"n": {}, "fid": {}, "fd_dino": {}}
    for name, ids in sets.items():
        f, d = metrics.frechet([gen[i] for i in ids], [ref[i] for i in ids])
        rec["n"][name] = len(ids); rec["fid"][name] = round(float(f), 3); rec["fd_dino"][name] = round(float(d), 3)
    return rec


def pairs_sheet(rows, left, right, path, labels):
    """rows: [(caption, ppl)], left/right: (3,S,S) uint8 per row -> a sheet with two pairs per line, pixels untouched."""
    S = left[0].shape[1]; gap, pad, head, cap = 8, 28, 46, 92
    pw = 2 * S + gap; W = pad * 3 + 2 * pw; n = (len(rows) + 1) // 2; H = pad + n * (head + S + cap) + pad // 2
    im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
    fb, f = ImageFont.truetype(FONT_B, 22), ImageFont.truetype(FONT, 17)
    for k, (c, _) in enumerate(rows):
        x0 = pad + (k % 2) * (pw + pad); y0 = pad + (k // 2) * (head + S + cap)
        d.text((x0, y0 + 10), labels[0], font=fb, fill="black"); d.text((x0 + S + gap, y0 + 10), labels[1], font=fb, fill="black")
        im.paste(Image.fromarray(left[k].transpose(1, 2, 0)), (x0, y0 + head))
        im.paste(Image.fromarray(right[k].transpose(1, 2, 0)), (x0 + S + gap, y0 + head))
        lines = textwrap.wrap(c, 104)[:3]
        if len(textwrap.wrap(c, 104)) > 3: lines[-1] = lines[-1][:100] + " ..."
        d.multiline_text((x0, y0 + head + S + 10), "\n".join(lines), font=f, fill=(60, 60, 60), spacing=5)
    im.save(path)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="the low-resolution weights"); p.add_argument("--cache", required=True)
    p.add_argument("--models", default="out/models"); p.add_argument("--metric-models", default=metrics.MODELS)
    p.add_argument("--run-dir", required=True, help="the fine-tune's run directory (meta.json, eval_prompts.json)")
    p.add_argument("--out", required=True); p.add_argument("--final", default=None, help="the fine-tune's final snapshot")
    a = p.parse_args()
    cfg = json.load(open(os.path.join(a.run_dir, "meta.json")))["config"]
    EP = [tuple(x) for x in json.load(open(os.path.join(a.run_dir, "eval_prompts.json")))["fid"]]
    metrics.MODELS = a.metric_models
    C = BucketCache(a.cache, "cuda", models=a.models)
    lat_ch = AE.SPECS[cfg["ae"]]["ch"]; shift = cfg.get("sample_shift") or cfg["shift"]; null_ctx, null_msk = C.null()
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    sp = os.path.join(a.out, "scores.json"); S = json.load(open(sp)) if os.path.exists(sp) else {}
    S["settings"] = {"steps": cfg["eval_steps"], "cfg": cfg["cfg"], "shift": shift, "seed": 777, "ckpt": os.path.basename(a.ckpt)}
    def save(): json.dump(S, open(sp, "w"), indent=1)

    plan, ref, ppl = [], [], []                          # as subset_fd.py: bucket by bucket, the same rows in the same order
    for b in C.names:
        vi = C.val_images(b)
        if vi is None or len(vi) == 0: continue
        vp = [(c, j) for bb, c, j in EP if bb == b and j < len(vi)]
        if not vp: continue
        plan.append((b, vp)); ref += [np.asarray(vi[j]) for _, j in vp]
        ppl += [bool(C.rows[b][int(C.val_idx[b][j])].get("ppl")) for _, j in vp]
    for b, _ in plan: assert C.buckets[b][0] % 16 == 0 and C.buckets[b][1] % 16 == 0, (b, C.buckets[b])
    print(f"{len(ref)} pairs, {sum(ppl)} with people", flush=True)

    # 1. no generation: what the scorer sees of full-size detail
    down_up = [resize(resize(r, r.shape[2] // 2, r.shape[1] // 2), r.shape[2], r.shape[1]) for r in ref]
    S["ref_updown"] = three(down_up, ref, ppl); save(); print("ref_updown", json.dumps(S["ref_updown"]), flush=True); del down_up

    # 2. the low-resolution weights at half shape, enlarged 2x
    aem = AE.load(cfg["ae"], os.path.join(a.models, cfg["ae"]), C.dev)
    model, step = load_model(a.ckpt, lat_ch, cfg["config"], device=C.dev, pos_scale=1.0)
    up, rows = [], []
    for b, vp in plan:
        ctx, msk = C.text_for([c for c, _ in vp]); W, H = C.buckets[b]
        z = generate(model, ctx, msk, null_ctx, null_msk, lat_ch, H // 16, W // 16, cfg["eval_steps"], cfg["cfg"], 777, shift, C.dev)
        small = decode_chunked(aem, z, C.mean, C.std); assert small.shape[2:] == (H // 2, W // 2), small.shape
        for (c, j), s in zip(vp, small):
            u = resize(s, W, H); up.append(u); fn = f"{b}_{j}.png"
            Image.fromarray(u.transpose(1, 2, 0)).save(os.path.join(a.out, "images", fn))
            rows.append({"file": fn, "bucket": b, "j": int(j), "ppl": ppl[len(rows)], "caption": c})
        print(f"  {b}: {len(vp)} at {W // 2}x{H // 2} -> {W}x{H}", flush=True)
    with open(os.path.join(a.out, "rows.jsonl"), "w") as f: f.write("".join(json.dumps(r) + "\n" for r in rows))
    assert all(u.shape == r.shape for u, r in zip(up, ref))
    S["up"] = {"step": step, **three(up, ref, ppl)}; save(); print("up", json.dumps(S["up"]), flush=True)
    del model; torch.cuda.empty_cache()

    # 3. control and figure: the final snapshot at full shape, generated as subset_fd.py generates it
    if a.final:
        sq = [i for i, r in enumerate(rows) if r["bucket"] == "1_1"]; rng = random.Random(0)
        pick = rng.sample([i for i in sq if ppl[i]], 4) + rng.sample([i for i in sq if not ppl[i]], 4)
        json.dump([rows[i]["file"] for i in pick], open(os.path.join(a.out, "pairs.json"), "w"))
        model, fstep = load_model(a.final, lat_ch, cfg["config"], device=C.dev, pos_scale=cfg.get("pos_scale"))
        fin = []
        for b, vp in plan:
            ctx, msk = C.text_for([c for c, _ in vp]); W, H = C.buckets[b]
            z = generate(model, ctx, msk, null_ctx, null_msk, lat_ch, H // 8, W // 8, cfg["eval_steps"], cfg["cfg"], 777, shift, C.dev)
            fin += list(decode_chunked(aem, z, C.mean, C.std)); print(f"  final {b}: {len(vp)}", flush=True)
        os.makedirs(os.path.join(a.out, "pairs"), exist_ok=True)
        for i in pick:
            Image.fromarray(fin[i].transpose(1, 2, 0)).save(os.path.join(a.out, "pairs", "final_" + rows[i]["file"]))
            Image.fromarray(up[i].transpose(1, 2, 0)).save(os.path.join(a.out, "pairs", "up_" + rows[i]["file"]))
        pairs_sheet([(rows[i]["caption"], ppl[i]) for i in pick], [up[i] for i in pick], [fin[i] for i in pick],
                    os.path.join(a.out, "pairs.png"), ("256 px weights, enlarged 2x", f"512 px, step {fstep:,}"))
        S["final"] = {"step": fstep, "ckpt": os.path.basename(a.final), **three(fin, ref, ppl)}; save()
        print("final", json.dumps(S["final"]), flush=True)
    metrics.unload()


if __name__ == "__main__":
    main()
