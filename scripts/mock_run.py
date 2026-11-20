"""Fabricate run directories that follow the 512 px run-files contract (notes/CONTRACTS.md), so monitor.html can be
developed and shown without a GPU.

    uv run --with pillow python scripts/mock_run.py --out out/runs                 # three runs, the long one live now
    uv run --with pillow python scripts/mock_run.py --out out/runs --end-ago 600   # its last lines are 10 min old: stale
    uv run --with pillow python scripts/mock_run.py --out out/runs --live 300      # then keep appending for 5 min

Runs written:
  mock512      8x RTX 5090, 24 per GPU, 104k steps, now at step ~41k. Episodes: rank 5 starved of data (steps 12k-15k),
               GPU 3 thermally throttled from step 20k on, a hang in a collective around step 29.9k (GPUs report 100%
               utilisation at low power, no log lines for 12 min), then a resume from the step 27.5k checkpoint.
  mock_arm_a   a 6k-step ablation arm (shift 2.8), finished.
  mock_arm_b   the same arm with shift 3.5, in progress. Open monitor.html?run=mock_arm_a,mock_arm_b for the A/B view.
"""
from __future__ import annotations
import argparse, json, math, os, random, shutil, time

GROUPS = ("patchify", "self_attn", "cross_attn", "mlp", "mod", "tokens", "out")
BUCKETS = {"1_1": [512, 512], "4_3": [576, 448], "3_4": [448, 576], "3_2": [640, 416], "2_3": [416, 640]}
P_BUCKET = {"1_1": .38, "4_3": .14, "3_4": .18, "3_2": .14, "2_3": .16}
WEIGHTS = {"pexels": .60, "flux": .25, "coco": .15}
WORLD, BS = 8, 24
GBS = WORLD * BS
BASE_MS = {"wait": 0.3, "text": 18.0, "fwd_bwd": 267.0, "opt": 8.0}   # + tokenize 9 ms inside text on this box
VAL_T0 = [0.95, 0.80, 0.68, 0.58, 0.50, 0.43, 0.37, 0.32, 0.28, 0.25]   # validation MSE per t bin at step 0 (t = 0: noise)
TRAIN_T0 = [0.98, 0.83, 0.70, 0.60, 0.52, 0.45, 0.39, 0.34, 0.30, 0.27]


def prompts(path):
    out = []
    for line in open(path):
        if line.startswith("#") or not line.strip(): continue
        cat, wh, seed, text = line.rstrip("\n").split("\t")
        w, h = map(int, wh.split("x"))
        out.append({"i": len(out), "cat": cat, "w": w, "h": h, "seed": int(seed), "text": text})
    return out


def share(rng, probs, n):
    """Observed shares of n draws from probs (a dict)."""
    keys = list(probs); c = dict.fromkeys(keys, 0)
    for _ in range(n): c[rng.choices(keys, weights=[probs[k] for k in keys])[0]] += 1
    return {k: round(c[k] / n, 4) for k in keys}


def film_image(p, step, q, tint, path):
    """A placeholder that 'converges' from noise to a fixed composition as q goes 0 -> 1, with the step printed."""
    from PIL import Image, ImageDraw
    w, h = p["w"] // 4, p["h"] // 4
    r = random.Random(p["seed"])
    base = Image.new("RGB", (w, h), tuple(int(60 + 150 * r.random()) for _ in range(3)))
    d = ImageDraw.Draw(base)
    for _ in range(3):
        x, y, s = r.random() * w, r.random() * h, (0.15 + 0.3 * r.random()) * min(w, h)
        col = tuple(min(255, int(c * tint[k])) for k, c in enumerate(int(40 + 215 * r.random()) for _ in range(3)))
        d.ellipse([x - s, y - s, x + s, y + s], fill=col)
    noise = Image.merge("RGB", [Image.effect_noise((w, h), 70).point(lambda v, o=o: max(0, min(255, v + o))) for o in (0, 10, -10)])
    img = Image.blend(noise, base, max(0.0, min(1.0, q)))
    ImageDraw.Draw(img).text((3, h - 12), f"{step}", fill=(255, 255, 255))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path, quality=80)


class Writer:
    """Builds one run: a timeline of steps with wall-clock times, then the files."""
    def __init__(self, out, name, steps_total, cfg, rng):
        self.dir = os.path.join(out, name); self.name = name; self.rng = rng
        shutil.rmtree(self.dir, ignore_errors=True); os.makedirs(os.path.join(self.dir, "film"))
        self.steps_total, self.cfg = steps_total, cfg
        self.metrics, self.gpu, self.scores = [], [], []   # (t, line) pairs; sorted and written at the end

    def meta(self, started):
        c = self.cfg
        m = {"run": self.name, "config": {"run": self.name, "bs": BS, "accum": 1, "steps": self.steps_total, "lr": c["lr"],
             "warmup": 1000, "decay_start": int(self.steps_total * .8), "shift": c["shift"], "ema": c["ema"], "pos_scale": 2.0,
             "cfg_drop": 0.1, "p_long": 0.5, "w_cos": 1.0, "w_disp": 0.5, "log_every": 20, "val_every": c["val_every"],
             "health_every": c["health_every"], "film_every": c["film_every"], "init": "out/runs/run1/ema_0400000.safetensors",
             "usd_per_hour": 5.2, "single_gpu_ips": 84.0, "seed": 0},
             "params_m": 209.4, "buckets": BUCKETS, "world": WORLD, "bs": BS, "accum": 1, "global_bs": GBS,
             "steps": self.steps_total, "usd_per_hour": 5.2, "single_gpu_ips": 84.0, "expected_ips": 636.0,
             "started": round(started, 3), "weights": WEIGHTS, "p_long": 0.5, "cfg_drop": 0.1}
        json.dump(m, open(os.path.join(self.dir, "meta.json"), "w"), indent=1)

    def write(self, end_ago):
        """Write the files, shifting all times so the last line is end_ago seconds old."""
        last = max(t for t, _ in self.metrics + self.gpu)
        shift = time.time() - end_ago - last
        with open(os.path.join(self.dir, "metrics.jsonl"), "w") as f:
            for t, line in sorted(self.metrics, key=lambda x: x[0]): f.write(json.dumps(line) + "\n")
        with open(os.path.join(self.dir, "gpu.jsonl"), "w") as f:
            for t, line in sorted(self.gpu, key=lambda x: x[0]):
                line["t"] = round(line["t"] + shift, 2); f.write(json.dumps(line) + "\n")
        mt = time.time() - end_ago
        for fn in os.listdir(self.dir):
            if fn.endswith((".jsonl", ".json")): os.utime(os.path.join(self.dir, fn), (mt, mt))
        return shift


def gpu_lines(t, rng, phase, slow_gpu=None, hot_gpu=None, power_limit=420.0):
    """One second of gpumon output: 8 GPU lines and one host line. phase: train | hang | idle."""
    out = []
    for g in range(WORLD):
        if phase == "train":
            util = 100 - abs(rng.gauss(0, 1.2))
            power = min(power_limit, rng.gauss(power_limit - 4, 6)); clock = rng.gauss(2610, 25); temp = rng.gauss(71 + g % 3, 0.8)
            thr = "sw_power_cap" if power > power_limit - 12 else ""
            if g == slow_gpu: util = rng.gauss(82, 4); power = rng.gauss(355, 12); thr = ""
            if g == hot_gpu:
                temp = rng.gauss(88, 0.7); clock = rng.gauss(2280, 30); power = rng.gauss(372, 8); thr = "sw_thermal_slowdown"
            mem = 24268 + rng.randint(-40, 40); tx, rx = rng.gauss(2400, 300), rng.gauss(2600, 300)
        elif phase == "hang":   # every rank spinning in a collective that never completes
            util, power, clock, temp, thr = 100.0, rng.gauss(112, 4), rng.gauss(2700, 10), rng.gauss(52, 1), ""
            mem, tx, rx = 24268, rng.gauss(2, 1), rng.gauss(2, 1)
        else:                   # restarting: no CUDA work
            util, power, clock, temp, thr = 0.0, rng.gauss(32, 2), 210.0, rng.gauss(38, 1), "gpu_idle"
            mem, tx, rx = 2, 0.0, 0.0
        out.append({"t": round(t, 2), "gpu": g, "util": round(max(0, min(100, util))), "mem": mem, "mem_total": 32607,
                    "power": round(power, 1), "power_limit": power_limit, "temp": round(temp), "clock": round(clock),
                    "throttle": thr, "pcie_tx": round(max(0, tx), 1), "pcie_rx": round(max(0, rx), 1), "pcie_gen": 5,
                    "pcie_width": 16})
    busy = phase == "train"
    out.append({"t": round(t + 0.01, 2), "host": {"load1": round(rng.gauss(14 if busy else 1.5, 0.6), 2), "cpus": 64,
                "ram_used_gb": round(rng.gauss(58 if busy else 12, 0.5), 1), "ram_total_gb": 251.5,
                "page_cache_gb": round(min(180, 40 + t / 120), 1), "disk_read_mb_s": round(max(0, rng.gauss(380 if busy else 0, 60)), 1)}})
    return out


def simulate(W, upto, rng, episodes, film_steps, quality, tint, start_t=0.0, val_shift=0.0, gpu_every=1.0, prompts_=None):
    """Steps 0..upto at log/val/health intervals, with wall-clock times. episodes: dict of step ranges -> behaviour."""
    c = W.cfg; t = start_t; seg_t0 = t; step = 0; seen = 0
    W.metrics.append((t, {"step": 0, "event": "start"}))
    gpu_next = t
    film_index = {"prompts": prompts_, "steps": [], "sampler": {"steps": 28, "cfg": 4.0, "shift": c["shift"], "pos_scale": 2.0}}
    val0 = None

    def lr_at(s):
        if s < 1000: return c["lr"] * (s + 1) / 1000
        d0 = int(W.steps_total * .8)
        return c["lr"] if s < d0 else c["lr"] * max(0.0, 1 - (s - d0) / (W.steps_total - d0))

    def film(s, t):
        film_index["steps"].append(s)
        for p in prompts_: film_image(p, s, quality(s), tint, os.path.join(W.dir, "film", str(s), f"{p['i']}.jpg"))
        json.dump(film_index, open(os.path.join(W.dir, "film", "index.json"), "w"))
        W.metrics.append((t, {"step": s, "event": "film", "file": f"film/{s}/"}))

    def val(s, t):
        nonlocal val0
        prog = 1 - math.exp(-s / 9000)
        def V(lag):
            p = 1 - math.exp(-max(0, s - lag) / 9000)
            tb = []
            for k, b in enumerate(VAL_T0):
                clean = k / 9
                rel = -0.10 * p * clean - 0.03 * p + (0.035 + val_shift) * (1 - clean) * max(0, (s - 15000) / 30000) * (k < 3)
                rel += 0.10 * p * clean * 10 * val_shift - val_shift * 3 * p * (1 - clean)   # a higher shift: noisy end better, clean end worse
                tb.append(round(b * (1 + rel + rng.gauss(0, 0.002)), 5))
            loss = sum(tb) / 10
            return {"loss": round(loss, 5), "t": tb, "src": {"pexels": round(loss * 1.06, 5), "flux": round(loss * 0.86, 5),
                    "coco": round(loss * 1.12, 5)}, "ppl": round(loss * 1.05, 5), "noppl": round(loss * 0.97, 5)}
        ema_lag = min(s, 6000 * (1 - prog) + 1500)
        W.metrics.append((t, {"step": s, "val": {"ema": V(ema_lag), "raw": V(0)}}))

    film(0, t); val(0, t); t += 40
    resumed = False
    while step < upto:
        e = episodes(step)
        if e.get("hang") and not resumed:
            # hang: GPUs spin, no lines, then the job is killed and resumed from the last checkpoint
            h_end = t + e["hang"]
            while gpu_next < h_end:
                W.gpu += [(x["t"], x) for x in gpu_lines(gpu_next, rng, "hang")]; gpu_next += gpu_every
            r_end = h_end + 150
            while gpu_next < r_end:
                W.gpu += [(x["t"], x) for x in gpu_lines(gpu_next, rng, "idle")]; gpu_next += gpu_every
            t = r_end; step = e["resume_from"]; seen = step * GBS; seg_t0 = t; resumed = True
            W.metrics.append((t, {"step": step, "event": "resume", "file": "ckpt_last.pt"}))
            W.resumed_at = t
            continue
        ms = dict(BASE_MS)
        ms_rank = [dict(ms) for _ in range(WORLD)]
        for r in range(WORLD):
            ms_rank[r]["wait"] = round(abs(rng.gauss(0.3, 0.15)), 1)
            ms_rank[r]["text"] = round(rng.gauss(18, 0.4), 1)
            ms_rank[r]["opt"] = round(rng.gauss(8, 0.2), 1)
        lag = 0.0
        if e.get("slow_rank") is not None:
            r = e["slow_rank"]; ms_rank[r]["wait"] = round(rng.gauss(45, 4), 1); lag = ms_rank[r]["wait"]
        extra = 22.0 if e.get("hot_gpu") is not None else 0.0
        for r in range(WORLD):   # every rank meets the slowest one at the sync: the others wait inside fwd_bwd
            own = ms_rank[r]["wait"] + ms_rank[r]["text"]
            ms_rank[r]["fwd_bwd"] = round(rng.gauss(267, 1.0) + extra + max(0.0, lag + 18 - own), 1)
        step_ms = max(sum(m.values()) for m in ms_rank)
        n = 20; dt = n * step_ms / 1000
        # gpu lines for this window
        while gpu_next < t + dt:
            W.gpu += [(x["t"], x) for x in gpu_lines(gpu_next, rng, "train", e.get("slow_gpu"), e.get("hot_gpu"))]
            gpu_next += gpu_every
        t += dt; step += n; seen += n * GBS
        prog = 1 - math.exp(-step / 12000)
        lt = [round(b * (1 - 0.07 * prog * (k / 9) - 0.02 * prog) * (1 + rng.gauss(0, 0.03)), 4) for k, b in enumerate(TRAIN_T0)]
        if rng.random() < 0.02: lt[rng.randrange(10)] = None
        mse = sum(x for x in lt if x is not None) / sum(x is not None for x in lt) * (1 + rng.gauss(0, 0.04))
        cos, disp = 0.21 - 0.02 * prog + rng.gauss(0, 0.006), 0.05 + rng.gauss(0, 0.004)
        warm = step < 1500
        gn = abs(rng.gauss(0.95 if warm else 0.42 - 0.08 * prog, 0.25 if warm else 0.05))
        line = {"step": step, "loss": round(mse + c.get("w_cos", 1) * cos + 0.5 * disp, 5), "loss_mse": round(mse, 5),
                "loss_cos": round(cos, 5), "loss_disp": round(disp, 5), "gnorm": round(gn, 4),
                "clip_frac": round(min(1, max(0, rng.gauss(0.55, 0.1))) if warm else (0.05 if rng.random() < 0.05 else 0.0), 3),
                "lr": lr_at(step), "ips": round(n * GBS / dt, 1), "secs": round(t - seg_t0, 1), "seen": seen,
                "bucket": rng.choices(list(P_BUCKET), weights=list(P_BUCKET.values()))[0], "loss_t": lt,
                "rank_ms": {k: [m[k] for m in ms_rank] for k in ("wait", "text", "fwd_bwd", "opt")},
                "data": {"src": share(rng, WEIGHTS, BS * n), "bucket": share(rng, P_BUCKET, n),
                         "mode": share(rng, {"empty": .1, "long": .5, "short": .4}, BS * n),
                         "tok": round(rng.gauss(57.5, 2.5), 1), "ppl": round(min(1, max(0, rng.gauss(0.41, 0.025))), 3)}}
        W.metrics.append((t, line))
        if step % c["health_every"] == 0:
            hl = {}
            for k, g in enumerate(GROUPS):
                scale = (0.6 + 0.25 * k) * (lr_at(step) / c["lr"])
                hl[g] = {"gnorm": round(abs(rng.gauss(0.08 + 0.03 * k, 0.01)), 5),
                         "upd": round(abs(rng.gauss(2.2e-3 * scale + 1e-6, 2e-4 * scale + 1e-7)), 7),
                         "dist": round((0.004 + 0.012 * k / 6) * math.sqrt(step / 1000), 5)}
            W.metrics.append((t + 0.001, {"step": step, "health": hl}))
        if step % c["val_every"] == 0:
            val(step, t + 0.002); t += 6
        if step % 2500 == 0:
            W.metrics.append((t + 0.003, {"step": step, "event": "checkpoint", "file": "ckpt_last.pt"}))
        if step % 10000 == 0:
            W.metrics.append((t + 0.004, {"step": step, "event": "ema_snapshot", "file": f"ema_{step:07d}.safetensors"}))
        if step in film_steps and step not in film_index["steps"]:
            film(step, t + 0.005); t += 35
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/runs")
    ap.add_argument("--prompts", default=os.path.join(os.path.dirname(__file__), "..", "prompts", "film512.tsv"))
    ap.add_argument("--end-ago", type=float, default=3.0, help="age in seconds of the long run's last lines")
    ap.add_argument("--live", type=float, default=0, help="then keep appending to mock512 for this many seconds")
    ap.add_argument("--upto", type=int, default=41000, help="the long run's current step")
    a = ap.parse_args()
    P = prompts(a.prompts)
    os.makedirs(a.out, exist_ok=True)

    # ---- the long run -------------------------------------------------------------------------------------------
    rng = random.Random(0)
    W = Writer(a.out, "mock512", 104000, {"lr": 1e-4, "shift": 2.8, "ema": 0.9999, "val_every": 500,
                                          "health_every": 200, "film_every": 2500}, rng)
    def ep(s):
        e = {}
        if 12000 <= s < 15000: e["slow_rank"] = 5; e["slow_gpu"] = 5
        if s >= 20000: e["hot_gpu"] = 3
        if 29880 <= s: e.update(hang=720, resume_from=27500)
        return e
    film_steps = {100, 250, 500, 1000, 1500, 2000, 3000, 4000, 5000, 7500} | set(range(10000, 200001, 2500))
    end = simulate(W, a.upto, rng, ep, film_steps, lambda s: 1 - math.exp(-(s + 60) / 6000), (1.0, 1.0, 1.0), prompts_=P)
    shift = W.write(a.end_ago)
    W.started = W.resumed_at + shift; W.meta(W.started)
    for k, s in enumerate(range(0, a.upto + 1, 10000)):
        p = 1 - math.exp(-s / 20000)
        W.scores.append({"step": s, "seen": s * GBS, "fid": round(24 - 7 * p + rng.gauss(0, .2), 2),
                         "fd_dino": round(310 - 70 * p + rng.gauss(0, 3), 1), "fid_ppl": round(38 - 8 * p, 2),
                         "fd_dino_ppl": round(420 - 70 * p, 1), "clip": round(.305 + .013 * p, 4),
                         "pickscore": round(20.6 + .5 * p, 3), "hps": round(.255 + .015 * p, 4), "obj_acc": round(.52 + .08 * p, 3),
                         "person_rate": round(.82 + .08 * p, 3), "aesthetic": round(5.1 + .3 * p, 3)})
    with open(os.path.join(W.dir, "scores.jsonl"), "w") as f:
        for line in W.scores: f.write(json.dumps(line) + "\n")
    print(f"mock512: step {a.upto}, last line {a.end_ago:.0f} s ago -> {W.dir}")

    # ---- two short ablation arms ---------------------------------------------------------------------------------
    arms = {}
    for name, shift_, upto, tint, vs, ago in (("mock_arm_a", 2.8, 6000, (1.0, 0.9, 0.85), 0.0, 2400),
                                              ("mock_arm_b", 3.5, 4200, (0.85, 0.95, 1.1), 0.02, a.end_ago)):
        r = random.Random(len(arms) + 7)
        A = Writer(a.out, name, 6000, {"lr": 1e-4, "shift": shift_, "ema": 0.999, "val_every": 250,
                                       "health_every": 100, "film_every": 500}, r)
        simulate(A, upto, r, lambda s: {}, set(range(500, 6001, 500)),
                 lambda s, k=1.0 + vs * 20: 1 - math.exp(-(s + 60) / 2500 * k), tint, val_shift=vs, prompts_=P)
        if upto >= 6000: A.metrics.append((max(t for t, _ in A.metrics) + 1, {"step": 6000, "event": "stop"}))
        sh = A.write(ago)
        A.meta(sh)
        arms[name] = A
        print(f"{name}: step {upto} -> {A.dir}")

    if a.live > 0: live(W, a.live, a.upto)


def live(W, secs, step):
    """Append to mock512 in real time, one log window per 6 s, gpu lines every second, writing each metrics line in
    two halves so the page sees half-written last lines."""
    rng = random.Random(1)
    mf = open(os.path.join(W.dir, "metrics.jsonl"), "a"); gf = open(os.path.join(W.dir, "gpu.jsonl"), "a")
    end = time.time() + secs; nxt = time.time()
    while time.time() < end:
        for x in gpu_lines(time.time(), rng, "train", hot_gpu=3): gf.write(json.dumps(x) + "\n")
        gf.flush()
        if time.time() >= nxt:
            step += 20
            line = json.dumps({"step": step, "loss": round(0.735 + rng.gauss(0, .02), 5), "gnorm": round(rng.gauss(.36, .04), 4),
                               "clip_frac": 0.0, "lr": 1e-4, "ips": round(rng.gauss(598, 4), 1), "seen": step * GBS,
                               "secs": round(time.time() - W.started, 1)})
            mf.write(line[: len(line) // 2]); mf.flush(); time.sleep(0.5); mf.write(line[len(line) // 2:] + "\n"); mf.flush()
            nxt += 6
        time.sleep(1)


if __name__ == "__main__":
    main()
