"""Two models on the same fixed prompts, several seeds each, for figures and for looking at failures: the low-resolution
weights at half of each prompt's shape and the full-size weights at the full shape.

    python scripts/prompt_sheets.py --prompts prompts/sheets512.tsv --run-dir out/runs/r --cache out/cache/c512 \
        --ckpt-lo out/models/tinydit256/model.safetensors --ckpt-hi out/runs/r/ema_0065000.safetensors \
        --out out/runs/r_sheets [--seeds 4 --steps 50]

The prompts file has one line per prompt: set <tab> WxH <tab> prompt (lines starting with # are skipped). Nothing is
picked: every prompt gets seeds 100, 101, ... in both models. Prompts of one shape are sampled as one batch per seed.
Writes <out>/lo/<nnn>_s<k>.png (as sampled, half size), <out>/hi/<nnn>_s<k>.jpg and index.json (set, shape, prompt and
files per prompt, the sampler settings and the two snapshots' steps).
"""
import argparse, json, os, sys
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from tinydit import ae as AE
from tinydit.data import BucketCache
from tinydit.sample import generate, decode_chunked, load_model


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", required=True); p.add_argument("--run-dir", required=True); p.add_argument("--cache", required=True)
    p.add_argument("--ckpt-lo", required=True); p.add_argument("--ckpt-hi", required=True); p.add_argument("--models", default="out/models")
    p.add_argument("--out", required=True); p.add_argument("--seeds", type=int, default=4); p.add_argument("--steps", type=int, default=50)
    a = p.parse_args()
    cfg = json.load(open(os.path.join(a.run_dir, "meta.json")))["config"]
    P = []
    for line in open(a.prompts):
        if line.strip() and not line.startswith("#"):
            s, wh, text = line.rstrip("\n").split("\t"); w, h = map(int, wh.split("x"))
            assert w % 16 == 0 and h % 16 == 0, wh
            P.append({"set": s, "w": w, "h": h, "prompt": text})
    C = BucketCache(a.cache, "cuda", models=a.models)
    lat_ch = AE.SPECS[cfg["ae"]]["ch"]; shift = cfg.get("sample_shift") or cfg["shift"]; null_ctx, null_msk = C.null()
    aem = AE.load(cfg["ae"], os.path.join(a.models, cfg["ae"]), C.dev)
    shapes = sorted({(q["w"], q["h"]) for q in P}); steps = {}
    for tag, ckpt, div, ps, ext in (("lo", a.ckpt_lo, 16, 1.0, "png"), ("hi", a.ckpt_hi, 8, cfg.get("pos_scale"), "jpg")):
        os.makedirs(os.path.join(a.out, tag), exist_ok=True)
        model, steps[tag] = load_model(ckpt, lat_ch, cfg["config"], device=C.dev, pos_scale=ps)
        for w, h in shapes:
            ids = [i for i, q in enumerate(P) if (q["w"], q["h"]) == (w, h)]
            ctx, msk = C.text_for([P[i]["prompt"] for i in ids])
            for k in range(a.seeds):
                z = generate(model, ctx, msk, null_ctx, null_msk, lat_ch, h // div, w // div, a.steps, cfg["cfg"], 100 + k, shift, C.dev)
                for i, im in zip(ids, decode_chunked(aem, z, C.mean, C.std)):
                    f = os.path.join(tag, f"{i:03d}_s{k}.{ext}"); P[i].setdefault(tag, []).append(f)
                    im = Image.fromarray(np.ascontiguousarray(im.transpose(1, 2, 0)))
                    im.save(os.path.join(a.out, f), **({"quality": 92, "subsampling": 0} if ext == "jpg" else {}))
            print(f"  {tag} {w}x{h}: {len(ids)} prompts x {a.seeds} seeds", flush=True)
        del model; torch.cuda.empty_cache()
    json.dump({"steps": a.steps, "cfg": cfg["cfg"], "shift": shift, "seeds": [100 + k for k in range(a.seeds)], "snapshot_steps": steps, "prompts": P},
              open(os.path.join(a.out, "index.json"), "w"), indent=1, ensure_ascii=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
