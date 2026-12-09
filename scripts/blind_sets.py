"""After scripts/baseline_up.py: the image sets of a blind comparison by eye, in two passes of --n pairs each (half with
people, half without), on captions that no earlier figure used and that no two passes share.

    python scripts/blind_sets.py --base out/runs/r_base256up --run-dir out/runs/r --ckpt out/models/tinydit256/model.safetensors \
        --final out/runs/r/ema_0065000.safetensors --cache out/cache/c512 --out out/runs/r_base256up/blind

  pass b (content):  the low-resolution sample as it was drawn, next to the full-size sample shrunk to half (bicubic)
  pass a (overall):  the low-resolution sample enlarged 2x (bicubic), next to the full-size sample
Both samples are regenerated here with the seeds of baseline_up.py / subset_fd.py; the enlarged ones are compared with
the saved files. Writes <out>/{b,a}/<nn><l|r>.png (pairs in shuffled order, sides drawn at random), page.json (per pass
and pair: caption and shown size; nothing that tells the sides apart) and key.json (which side is which, the row, its
people flag and source), to be kept away from whoever votes.
"""
import argparse, json, os, random, sys
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from tinydit import ae as AE
from tinydit.data import BucketCache
from tinydit.sample import generate, decode_chunked, load_model
from baseline_up import resize


def png(img, path):
    Image.fromarray(np.ascontiguousarray(img.transpose(1, 2, 0))).save(path)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True); p.add_argument("--run-dir", required=True); p.add_argument("--ckpt", required=True)
    p.add_argument("--final", required=True); p.add_argument("--cache", required=True); p.add_argument("--models", default="out/models")
    p.add_argument("--out", required=True); p.add_argument("--n", type=int, default=64); p.add_argument("--seed", type=int, default=20261209)
    a = p.parse_args()
    cfg = json.load(open(os.path.join(a.run_dir, "meta.json")))["config"]
    EP = [tuple(x) for x in json.load(open(os.path.join(a.run_dir, "eval_prompts.json")))["fid"]]
    C = BucketCache(a.cache, "cuda", models=a.models)
    lat_ch = AE.SPECS[cfg["ae"]]["ch"]; shift = cfg.get("sample_shift") or cfg["shift"]; null_ctx, null_msk = C.null()
    rows = [json.loads(l) for l in open(os.path.join(a.base, "rows.jsonl"))]
    plan, src = [], []
    for b in C.names:
        vi = C.val_images(b)
        if vi is None or len(vi) == 0: continue
        vp = [(c, j) for bb, c, j in EP if bb == b and j < len(vi)]
        if not vp: continue
        plan.append((b, vp)); src += [C.rows[b][int(C.val_idx[b][j])].get("src", "") for _, j in vp]
    assert [(r["bucket"], r["j"]) for r in rows] == [(b, int(j)) for b, vp in plan for _, j in vp]

    # the draw, before anything is generated: rows no earlier figure used, half with people, no row in both passes
    used = set(json.load(open(os.path.join(a.base, "pairs.json"))))
    used |= {q["id"] + ".png" for q in json.load(open(os.path.join(a.base, "cmp.json")))["pairs"]}
    rng = random.Random(a.seed); h = a.n // 2
    pp = rng.sample([i for i, r in enumerate(rows) if r["ppl"] and r["file"] not in used], 2 * h)
    nn = rng.sample([i for i, r in enumerate(rows) if not r["ppl"] and r["file"] not in used], 2 * h)
    passes = {"b": pp[:h] + nn[:h], "a": pp[h:] + nn[h:]}
    for k in passes: rng.shuffle(passes[k])
    assert not set(passes["a"]) & set(passes["b"]) and len(set(passes["a"]) | set(passes["b"])) == 2 * a.n
    left512 = {k: [rng.random() < 0.5 for _ in v] for k, v in passes.items()}
    print(f"drawn: {len(used)} rows excluded, {a.n} pairs per pass", flush=True)

    aem = AE.load(cfg["ae"], os.path.join(a.models, cfg["ae"]), C.dev)
    def sample(ckpt, div, pos_scale):
        model, step = load_model(ckpt, lat_ch, cfg["config"], device=C.dev, pos_scale=pos_scale); out = []
        for b, vp in plan:
            ctx, msk = C.text_for([c for c, _ in vp]); W, H = C.buckets[b]
            z = generate(model, ctx, msk, null_ctx, null_msk, lat_ch, H // div, W // div, cfg["eval_steps"], cfg["cfg"], 777, shift, C.dev)
            out += list(decode_chunked(aem, z, C.mean, C.std)); print(f"  step {step} {b}: {len(vp)}", flush=True)
        del model; torch.cuda.empty_cache(); return out
    small = sample(a.ckpt, 16, 1.0)                      # as baseline_up.py draws them
    fin = sample(a.final, 8, cfg.get("pos_scale"))       # as subset_fd.py draws them

    page, key, worst = {}, {}, 0
    for k, ids in passes.items():
        os.makedirs(os.path.join(a.out, k), exist_ok=True); page[k], key[k] = [], []
        for n, (i, l5) in enumerate(zip(ids, left512[k])):
            H, W = fin[i].shape[1:]; up = resize(small[i], W, H)
            saved = np.asarray(Image.open(os.path.join(a.base, "images", rows[i]["file"])).convert("RGB")).transpose(2, 0, 1)
            worst = max(worst, int(np.abs(up.astype(np.int16) - saved.astype(np.int16)).max())); up = saved   # the sample that was scored
            lo, hi = (small[i], resize(fin[i], W // 2, H // 2)) if k == "b" else (up, fin[i])
            assert lo.shape == hi.shape
            png(hi if l5 else lo, os.path.join(a.out, k, f"{n + 1:02d}l.png")); png(lo if l5 else hi, os.path.join(a.out, k, f"{n + 1:02d}r.png"))
            page[k].append({"cap": rows[i]["caption"], "w": int(lo.shape[2]), "h": int(lo.shape[1])})
            key[k].append({"n": n + 1, "file": rows[i]["file"], "ppl": bool(rows[i]["ppl"]), "src": src[i], "left": "512" if l5 else "256"})
    json.dump(page, open(os.path.join(a.out, "page.json"), "w"), ensure_ascii=False)
    json.dump({"seed": a.seed, "passes": key}, open(os.path.join(a.out, "key.json"), "w"), indent=1)
    for k in key:
        print(k, "pairs", len(key[k]), "people", sum(q["ppl"] for q in key[k]), "512 on the left", sum(q["left"] == "512" for q in key[k]), flush=True)
    print("largest pixel difference between the regenerated enlarged samples and the saved ones:", worst, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
