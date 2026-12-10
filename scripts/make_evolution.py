"""A run's filmstrip as one picture: the same prompts and seeds at a few checkpoints (docs/scaling/evolution.jpg).

    python scripts/make_evolution.py out/runs/s512 docs/scaling [--video]

Reads film/<step>/<i>.jpg and film/index.json, which the trainer writes (notes/RUNFILES.md): EMA weights, the sampler
of index.json, step 0 before the first update. The prompts shown are COLS below, picked by eye from the 32 of
prompts/film512.tsv. --video also writes evolution.mp4, every checkpoint of seven prompts (needs imageio-ffmpeg).
"""
import json, os, subprocess, sys
from PIL import Image, ImageDraw, ImageFont
RUN, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
FILM = os.path.join(RUN, "film"); IDX = json.load(open(FILM + "/index.json"))
P = {p["i"]: p for p in IDX["prompts"]}; STEPS = IDX["steps"]; LAST = STEPS[-1]; BATCH = 192
COLS, AT = (0, 29, 16, 27, 1), (0, 250, 1000, 2000, LAST)       # the picture: prompts across, steps down
ROWS = [[29, 16, 17, 1], [20, 27, 0]]                           # the video: two rows of prompts
F = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"; FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
font = lambda s, b=False: ImageFont.truetype(FB if b else F, s)
img = lambda step, i: Image.open(f"{FILM}/{step}/{i}.jpg").convert("RGB")

def seen(step):
    n = step * BATCH
    return f"{n / 1e6:.1f}M images" if n >= 1e7 else f"{n / 1e6:.2f}M images" if n >= 1e6 else f"{n // 1000}k images"

def wrap(d, text, f, width, lines):
    out, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) <= width: cur = t
        else: out.append(cur); cur = w
    out.append(cur)
    if len(out) > lines:
        out = out[:lines]
        while d.textlength(out[-1] + " …", font=f) > width: out[-1] = out[-1].rsplit(" ", 1)[0]
        out[-1] = out[-1].rstrip(",.") + " …"
    return out

def still(out, h=344, g=6, pad=20, lab=214):
    BG, INK, INK2 = (252, 252, 251), (11, 11, 11), (82, 81, 78); fb, f, fs = font(22, True), font(19), font(17)
    note = lambda s: ["256 px weights", "sampled at 512 px"] if s == 0 else [seen(s), "the released weights"] if s == LAST \
        else [seen(s), f"{100 * s / LAST:.0f}% of the run"] if s == 2000 else [seen(s)]
    ws = [round(h * P[i]["w"] / P[i]["h"]) for i in COLS]; top = pad + 40; cap = 3 * 23 + 12
    im = Image.new("RGB", (pad + lab + sum(ws) + g * (len(COLS) - 1) + pad, top + len(AT) * (h + g) - g + cap + pad), BG)
    d = ImageDraw.Draw(im)
    d.text((pad, pad), f"tinydit, 256 px → 512 px fine-tune: the same prompts and seeds at {len(AT)} checkpoints", font=fb, fill=INK)
    for r, s in enumerate(AT):
        y = top + r * (h + g); x = pad + lab; d.text((pad, y + 6), f"step {s:,}", font=fb, fill=INK)
        for n, ln in enumerate(note(s)): d.text((pad, y + 40 + n * 25), ln, font=f, fill=INK2)
        for i, w in zip(COLS, ws): im.paste(img(s, i).resize((w, h), Image.LANCZOS), (x, y)); x += w + g
    x = pad + lab; y = top + len(AT) * (h + g) + 2
    for i, w in zip(COLS, ws):
        for n, ln in enumerate(wrap(d, P[i]["text"], fs, w - 6, 3)): d.text((x, y + n * 23), ln, font=fs, fill=INK2)
        x += w + g
    im.save(out, quality=93, subsampling=0); print(out, im.size)

def video(out, W=1920, H=1080, fps=30, side=24, g=6, head=58, bot=8):
    import imageio_ffmpeg
    BG, FG, DIM, ACC = (14, 14, 16), (240, 240, 238), (150, 150, 148), (255, 122, 89)
    free = H - head - bot - g * (len(ROWS) - 1); hs = [(W - 2 * side - g * (len(r) - 1)) / sum(P[i]["w"] / P[i]["h"] for i in r) for r in ROWS]
    k = min(1.0, free / sum(hs)); hs = [int(h * k) for h in hs]; box = {}; y = head + (free - sum(hs)) // 2
    for r, h in zip(ROWS, hs):                                  # each row as wide as the frame, at its own height
        ws = [round(h * P[i]["w"] / P[i]["h"]) for i in r]; x = (W - sum(ws) - g * (len(r) - 1)) // 2
        for i, w in zip(r, ws): box[i] = (x, y, w, h); x += w + g
        y += h + g
    def canvas(step):
        im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im, "RGBA"); fc = font(15)
        for i, (x, y, w, h) in box.items():
            im.paste(img(step, i).resize((w, h), Image.LANCZOS), (x, y)); ls = wrap(d, P[i]["text"], fc, w - 20, 2); bh = len(ls) * 20 + 12
            d.rectangle((x, y + h - bh, x + w, y + h), fill=(0, 0, 0, 150))
            for n, ln in enumerate(ls): d.text((x + 10, y + h - bh + 6 + n * 20), ln, font=fc, fill=(255, 255, 255, 235))
        return im
    def header(im, step):
        d = ImageDraw.Draw(im); fb, f = font(24, True), font(22); d.text((side, 13), "tinydit", font=fb, fill=FG)
        d.text((side + d.textlength("tinydit", font=fb) + 14, 15), "256 px → 512 px fine-tune · same prompts and seeds at every checkpoint", font=f, fill=DIM)
        a = f"step {step:,} of {LAST:,}"; b = "256 px weights sampled at 512 px" if step == 0 else seen(step)
        wb = d.textlength(b, font=f); wa = d.textlength(a, font=fb)
        d.text((W - side - wb, 15), b, font=f, fill=ACC if step == 0 else DIM); d.text((W - side - wb - 16 - wa, 13), a, font=fb, fill=FG)
        d.rectangle((side, head - 9, W - side, head - 6), fill=(48, 48, 52))
        d.rectangle((side, head - 9, side + round((W - 2 * side) * step / LAST), head - 6), fill=ACC); return im
    hold = {0: 60, 100: 27, 250: 30, 500: 30, 1000: 33, 2000: 45, LAST: 90}             # frames; every other step gets 4
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    cur = canvas(STEPS[0])
    for n, s in enumerate(STEPS):
        nxt = canvas(STEPS[n + 1]) if n + 1 < len(STEPS) else None; h = hold.get(s, 4); fade = 0 if nxt is None else min(8, h // 2)
        frame = header(cur.copy(), s).tobytes()
        for _ in range(h - fade): ff.stdin.write(frame)
        for j in range(fade): ff.stdin.write(header(Image.blend(cur, nxt, (j + 1) / (fade + 1)), s).tobytes())
        cur = nxt
    ff.stdin.close(); ff.wait(); print(out)

if __name__ == "__main__":
    still(os.path.join(OUT, "evolution.jpg"))
    if "--video" in sys.argv: video(os.path.join(OUT, "evolution.mp4"))
