"""Figures of docs/scaling from the prompt sheets (scripts/prompt_sheets.py). The three comparisons follow fixed rules;
only showcase.jpg is picked by eye, and its list is SHOWCASE below.

    python scripts/make_scaling_figures.py out/runs/r_sheets docs/scaling

  before_after.jpg  the first prompt of each 512x512 prompt set, first seed: 256 px model enlarged 2x | 512 px model
  people.jpg        the portrait and full-body prompts, first seed, same pairing
  hard.jpg          the eight hard prompts, four seeds each, both models
  showcase.jpg      thirteen samples of the 512 px model picked by eye from the 304 on the sheets
"""
import json, os, sys, textwrap
from PIL import Image, ImageDraw, ImageFont
S, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
P = json.load(open(S + "/index.json"))["prompts"]
F = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"; FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
BG, INK, INK2 = (252, 252, 251), (11, 11, 11), (82, 81, 78)
lo = lambda q, k=0: Image.open(os.path.join(S, q["lo"][k])).convert("RGB").resize((q["w"], q["h"]), Image.BICUBIC)
hi = lambda q, k=0: Image.open(os.path.join(S, q["hi"][k])).convert("RGB")

def pairs(qs, cols, out, fs=22):
    """rows of `cols` pairs; a pair is the enlarged image and the full-size one, 4 px apart, caption below."""
    f, fb = ImageFont.truetype(F, fs), ImageFont.truetype(FB, fs); lh = fs + 6; gap, pad, cap = 28, 16, 2 * lh + 10
    cw = max(2 * q["w"] + 4 for q in qs); rows = [qs[i:i + cols] for i in range(0, len(qs), cols)]
    W = cols * cw + (cols - 1) * gap + 2 * pad; H = pad + lh + 8 + sum(max(q["h"] for q in r) + cap + pad for r in rows)
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im); y = pad
    for c in range(cols):
        x = pad + c * (cw + gap); d.text((x, y), "256 px model, enlarged 2×", font=fb, fill=INK); d.text((x + cw // 2 + 2, y), "512 px model", font=fb, fill=INK)
    y += lh + 8
    for r in rows:
        rh = max(q["h"] for q in r)
        for c, q in enumerate(r):
            x = pad + c * (cw + gap) + (cw - (2 * q["w"] + 4)) // 2
            im.paste(lo(q), (x, y)); im.paste(hi(q), (x + q["w"] + 4, y))
            lines = textwrap.wrap(q["prompt"], width=int((2 * q["w"]) / (fs * 0.56)))[:2]
            if len(textwrap.wrap(q["prompt"], width=int((2 * q["w"]) / (fs * 0.56)))) > 2: lines[-1] = lines[-1][:-1] + "…"
            for i, ln in enumerate(lines): d.text((x, y + q["h"] + 6 + i * lh), ln, font=f, fill=INK2)
        y += rh + cap + pad
    im.save(os.path.join(OUT, out), quality=88, optimize=True); print(out, im.size, round(os.path.getsize(os.path.join(OUT, out)) / 1e6, 2), "MB")

def seeds(qs, out, cell=256, fs=20):
    """one row per prompt: four seeds of the enlarged model, four of the full-size one, each shown at `cell` px."""
    f, fb = ImageFont.truetype(F, fs), ImageFont.truetype(FB, fs); lh = fs + 6; pad, mid = 12, 20; n = len(qs[0]["hi"])
    W = 2 * pad + 2 * n * cell + (2 * n - 2) * 4 + mid; H = pad + lh + 6 + len(qs) * (cell + lh + 12) + pad
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im); x2 = pad + n * (cell + 4) - 4 + mid
    d.text((pad, pad), "256 px model, enlarged 2×", font=fb, fill=INK); d.text((x2, pad), "512 px model", font=fb, fill=INK); y = pad + lh + 6
    for q in qs:
        d.text((pad, y), q["prompt"], font=f, fill=INK2); y += lh + 2
        for k in range(n):
            im.paste(lo(q, k).resize((cell, cell), Image.LANCZOS), (pad + k * (cell + 4), y)); im.paste(hi(q, k).resize((cell, cell), Image.LANCZOS), (x2 + k * (cell + 4), y))
        y += cell + 10
    im.save(os.path.join(OUT, out), quality=88, optimize=True); print(out, im.size, round(os.path.getsize(os.path.join(OUT, out)) / 1e6, 2), "MB")

# (line of the prompt in prompts/sheets512.tsv counted from 0, seed - 100), one list per row of the figure
SHOWCASE = [[(64, 3), (73, 1), (12, 2), (3, 2)],
            [(16, 1), (7, 0), (63, 1), (18, 2)],
            [(6, 2), (74, 2), (34, 0), (14, 0), (49, 3)]]

def showcase(rows, out, fs=20, g=8):
    """full-size model only: every row as wide as the figure at its own height, no sample enlarged, caption below."""
    f = ImageFont.truetype(F, fs); lh = fs + 6; pad, cap = 16, 2 * lh + 8
    R = [[(hi(P[i], k), P[i]["prompt"]) for i, k in r] for r in rows]; A = [sum(t.width / t.height for t, _ in r) for r in R]
    W = int(min(a * min(t.height for t, _ in r) + g * (len(r) - 1) for r, a in zip(R, A)))       # the widest figure that enlarges no row
    hs = [int((W - g * (len(r) - 1)) / a) for r, a in zip(R, A)]
    im = Image.new("RGB", (W + 2 * pad, pad + sum(h + cap + pad for h in hs)), BG); d = ImageDraw.Draw(im); y = pad
    for r, h in zip(R, hs):
        x = pad
        for t, text in r:
            t = t.resize((round(t.width * h / t.height), h), Image.LANCZOS); im.paste(t, (x, y))
            lines = textwrap.wrap(text, width=int(t.width / (fs * 0.56)))
            if len(lines) > 2: lines = lines[:2]; lines[-1] = lines[-1].rstrip(" ,.") + "…"
            for n, ln in enumerate(lines): d.text((x, y + h + 6 + n * lh), ln, font=f, fill=INK2)
            x += t.width + g
        y += h + cap + pad
    im.save(os.path.join(OUT, out), quality=90, optimize=True); print(out, im.size, round(os.path.getsize(os.path.join(OUT, out)) / 1e6, 2), "MB")

first = {}
for q in P:
    if (q["w"], q["h"]) == (512, 512): first.setdefault(q["set"], q)
sq = list(first.values())
pairs(sq[:8], 2, "before_after.jpg")
pairs([q for q in P if q["set"] in ("people: portrait", "people: full body")], 2, "people.jpg")
seeds([q for q in P if q["set"] == "hard"], "hard.jpg")
showcase(SHOWCASE, "showcase.jpg")
