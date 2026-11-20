"""Zero-shot check before a resolution stage: sample the 256 px model at 512 px with integer RoPE positions
(pos_scale 1.0: distances up to 39 tokens, the model has seen 19) and with positions scaled to the trained
range (pos_scale 0.5), each at the training timestep shift and at the resolution-scaled one.

    python scripts/pos_test.py --models <dir with t5/ flux2/ clip/> --ckpt model.safetensors --stats stats.json --out out/pos_test

Writes one grid per shape (rows = variants, columns = prompts) and scores.json with CLIP score per variant.
"""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tinydit import ae as AE, text as T, metrics
from tinydit.sample import load_model, generate, decode_chunked

PEOPLE = ["A portrait photo of a woman with curly red hair, smiling, soft window light",
          "A man in a blue jacket walking a dog on a city street",
          "Two children playing football on a grass field",
          "A close-up photo of an elderly man with a grey beard wearing a wool hat",
          "A group of four friends sitting at a table in a cafe, laughing",
          "A full-body photo of a woman in a yellow dress standing on a beach",
          "A chef in a white uniform cooking in a restaurant kitchen",
          "A young man with glasses reading a book in a library"]

p = argparse.ArgumentParser()
p.add_argument("--models", required=True); p.add_argument("--ckpt", required=True); p.add_argument("--stats", required=True)
p.add_argument("--out", default="out/pos_test"); p.add_argument("--novel", default="prompts/novel.txt")
p.add_argument("--steps", type=int, default=20); p.add_argument("--cfg", type=float, default=4.0); p.add_argument("--seed", type=int, default=1234)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True); metrics.MODELS = a.models
dev = "cuda"
st = json.load(open(a.stats))
mean = torch.tensor(st["mean"], device=dev).view(1, -1, 1, 1).float(); std = torch.tensor(st["std"], device=dev).view(1, -1, 1, 1).float()
model, _ = load_model(a.ckpt, 32, "run1")
tok, enc = T.load(os.path.join(a.models, "t5")); aem = AE.load("flux2", os.path.join(a.models, "flux2"))
novel = [l.strip() for l in open(a.novel) if l.strip()] if os.path.exists(a.novel) else []
prompts = PEOPLE + novel


def encode(texts):
    e, m = T.embed_mixed(tok, enc, texts, [len(t.split()) > 30 for t in texts], dev)
    e2 = torch.zeros(e.shape[0], T.MAX_LONG, T.D_MODEL, device=dev); e2[:, :e.shape[1]] = e.float()
    m2 = torch.zeros(e.shape[0], T.MAX_LONG, device=dev, dtype=torch.bool); m2[:, :m.shape[1]] = m
    return e2, m2


ctx, msk = encode(prompts); ne, nm = T.embed(tok, enc, [""], T.MAX_SHORT); ne = ne.float()
def split(k, n=16, lo=0.5):
    """Integer positions for the k highest frequencies, halved for the rest."""
    return [1.0] * k + [lo] * (n - k)


def ramp(k0, k1, n=16, lo=0.5):
    """1.0 up to pair k0, then a linear ramp down to `lo` at pair k1."""
    return [1.0 if i < k0 else lo if i >= k1 else 1.0 - (1.0 - lo) * (i - k0 + 1) / (k1 - k0 + 1) for i in range(n)]


VARIANTS = [("integer positions, shift 2.8", 1.0, 2.8), ("integer positions, shift 5.66", 1.0, 5.66),
            ("halved positions, shift 2.8", 0.5, 2.8), ("halved positions, shift 5.66", 0.5, 5.66)]
if os.environ.get("POS_SPLIT"):
    VARIANTS = [("integer", 1.0, 2.8)] + [(f"split: {k} highest frequencies integer, rest halved", split(k), 2.8) for k in (1, 2, 3, 4, 6, 8)] \
               + [("ramp 2..6", ramp(2, 6), 2.8), ("halved", 0.5, 2.8)]
scores = {}


def run(W, H, scale, shift):
    model.pos_scale = scale
    z = generate(model, ctx, msk, ne, nm, 32, H // 8, W // 8, a.steps, a.cfg, a.seed, shift)
    return decode_chunked(aem, z, mean, std)


def grid(rows, labels, path, ncol=8):
    from PIL import Image, ImageDraw
    h, w = rows[0].shape[2], rows[0].shape[3]; pad = 28
    g = Image.new("RGB", (ncol * w, len(rows) * (h + pad)), "white"); d = ImageDraw.Draw(g)
    for r, (imgs, lab) in enumerate(zip(rows, labels)):
        d.text((6, r * (h + pad) + 6), lab, fill="black")
        for c in range(ncol): g.paste(Image.fromarray(imgs[c].transpose(1, 2, 0)), (c * w, r * (h + pad) + pad))
    g.save(path, quality=90); g.resize((g.width // 2, g.height // 2)).save(path.replace(".jpg", "_half.jpg"), quality=88)


# the model at its own resolution, for reference
ref = run(256, 256, 1.0, 2.8); scores["256x256 native"] = float(np.mean(metrics.clip_score(ref, prompts)))
for W, H in ((512, 512), (416, 640)):
    rows, labels = [], []
    for name, scale, shift in VARIANTS:
        img = run(W, H, scale, shift); cs = metrics.clip_score(img, prompts)
        key = f"{W}x{H} {name}"; scores[key] = float(np.mean(cs)); scores[key + " (people prompts)"] = float(np.mean(cs[:len(PEOPLE)]))
        rows.append(img); labels.append(f"{key}   CLIP {scores[key]:.4f}")
        print(key, round(scores[key], 4), "| people", round(scores[key + " (people prompts)"], 4), flush=True)
    grid(rows, labels, os.path.join(a.out, f"grid_{W}x{H}_people.jpg"))
    grid([r[len(PEOPLE):] for r in rows], labels, os.path.join(a.out, f"grid_{W}x{H}_novel.jpg"))
scores["n_prompts"] = len(prompts); scores["se_note"] = "CLIP ViT-B/32, one seed per prompt"
json.dump(scores, open(os.path.join(a.out, "scores.json"), "w"), indent=1)
print(json.dumps(scores, indent=1))
