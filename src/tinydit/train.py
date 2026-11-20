"""Training loop, on one GPU or under DDP.

    python -m tinydit.train --run r --bs 32 ...                                      # one process, one GPU
    torchrun --standalone --nproc-per-node 8 -m tinydit.train --run r --bs 24 ...    # DDP: --bs is per GPU

Data comes from data.BucketCache (one aspect bucket per batch, captions tokenized in its loader thread and encoded
live by T5, latents prefetched from memmaps). torch.compile is on by default: one static graph per bucket shape.

Under DDP every rank holds the same weights and runs the same bucket shape at each step on its own rows, noise and
timesteps; backward() all-reduces (averages) the gradients, so every rank then takes the same optimizer step.
Rank 0 alone logs, keeps the EMA and writes checkpoints and snapshots. The validation and the filmstrip are spread
over all ranks: rank 0 broadcasts its EMA into every rank's eval copy of the model first. The full metrics (FID,
CLIP, PickScore, ...) are scored from EMA snapshots by tinydit.evalckpt, on any machine.

Run directory files and their keys: notes/RUNFILES.md. Checkpoints: `ckpt_last.pt` (fp32 weights + optimizer + EMA
+ step, for exact resume; rotated) and `ema_<step>.safetensors` (bf16 EMA weights only, for eval / inference).
"""
from __future__ import annotations
import argparse, builtins, contextlib, datetime, io, json, os, random, signal, time
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.abspath("out/inductor_cache"))
import numpy as np, torch, torch._dynamo
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from . import ae as AE, flow, text as T
from .data import BucketCache
from .model import TinyDiT, CONFIGS
STOP = False
def _sig(*a):
    global STOP; STOP = True
    print("\n[signal] finishing step then checkpointing...", flush=True)


class EMA:
    """fp32 shadow weights, foreach update, decay warmed up as min(decay, (1+t)/(10+t))."""
    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.keys = [k for k, v in model.state_dict().items() if v.dtype.is_floating_point]
        self.shadow = [model.state_dict()[k].detach().clone().float() for k in self.keys]
        self.t = 0
    @torch.no_grad()
    def update(self, model):
        self.t += 1
        d = min(self.decay, (1 + self.t) / (10 + self.t))
        sd = model.state_dict()
        src = [sd[k].detach() for k in self.keys]
        if src[0].dtype != torch.float32: src = [s.float() for s in src]
        torch._foreach_lerp_(self.shadow, src, 1 - d)
    def state_dict(self):
        return {"t": self.t, "shadow": {k: v.cpu() for k, v in zip(self.keys, self.shadow)}}
    def load_state_dict(self, st, device="cuda"):
        self.t = st.get("t", 0); sh = st["shadow"]
        self.shadow = [sh[k].to(device).float() for k in self.keys]
    def copy_to(self, model):
        sd = model.state_dict(); ema = dict(zip(self.keys, self.shadow))
        return {k: (ema[k].to(v.dtype) if k in ema else v) for k, v in sd.items()}
    def bf16_state(self):
        return {k: v.to(torch.bfloat16).cpu().contiguous() for k, v in zip(self.keys, self.shadow)}


class Phases:
    """Where one step's time goes on this rank, in ms. Measured on log steps only: it waits for the GPU at every
    boundary so queued work is billed to the phase that queued it, which costs the CPU/GPU overlap a normal step has.
    fwd is this rank's own compute; bwd also holds the gradient all-reduce, so it absorbs any wait for a slower rank."""
    KEYS = ("wait", "text", "fwd", "bwd", "opt")
    def __init__(self, on, cuda):
        self.on, self.cuda, self.ms = on, cuda, dict.fromkeys(self.KEYS, 0.0)
        if on: self._sync(); self.t = time.perf_counter()
    def _sync(self):
        if self.cuda: torch.cuda.synchronize()
    def lap(self, key):
        if not self.on: return
        self._sync(); t = time.perf_counter(); self.ms[key] += (t - self.t) * 1e3; self.t = t


def lr_at(step, base, warmup, total=None, decay_start=None):
    """Warm-up, then constant, then a linear decay to zero over the last stretch of the run
    (warmup-stable-decay; the EMA weights are what get used, so ending at zero is fine)."""
    lr = base * min(1.0, (step + 1) / max(warmup, 1))
    if total and decay_start is not None and step >= decay_start:
        lr *= max(0.0, (total - step) / max(total - decay_start, 1))
    return lr


def group_of(name):
    """Parameter group for the health numbers: patchify, self_attn, cross_attn, mlp, mod, tokens, out."""
    if name == "registers" or name.endswith("null_kv"): return "tokens"
    if name.startswith("patchify"): return "patchify"
    if name.startswith(("t_embed", "ada_shared", "ada_out")) or name.endswith(".mod"): return "mod"
    if name.startswith(("norm_out", "out")): return "out"
    return {"attn": "self_attn", "n1": "self_attn", "cross": "cross_attn", "n2": "cross_attn", "ff": "mlp", "n3": "mlp"}[name.split(".")[2]]


def film_prompts(path, res):
    """prompts/film512.tsv: category, WxH at 512 px, seed, prompt per line; shapes scaled to the cache's resolution."""
    out = []
    for line in open(path):
        if not line.strip() or line.startswith("#"): continue
        cat, wh, seed, text = line.rstrip("\n").split("\t")[:4]
        w, h = (16 * round(int(x) * res / 512 / 16) for x in wh.split("x"))
        out.append({"i": len(out), "cat": cat, "w": w, "h": h, "seed": int(seed), "text": text})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="run1"); p.add_argument("--cache", default="out/cache/run1")
    p.add_argument("--models", default="out/models"); p.add_argument("--ae", default="flux2")
    p.add_argument("--config", default="run1")
    p.add_argument("--steps", type=int, default=400000)
    p.add_argument("--bs", type=int, default=256, help="batch per GPU (per process); global batch = bs * accum * GPUs")
    p.add_argument("--accum", type=int, default=1, help="micro-batches per optimizer step; gradients sync on the last one")
    p.add_argument("--lr", type=float, default=2e-4); p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--decay-start", type=int, default=300000, help="step where the linear decay to zero begins (-1 = none)")
    p.add_argument("--cfg-drop", type=float, default=0.10); p.add_argument("--p-long", type=float, default=0.50)
    p.add_argument("--long-mode", choices=["sentences", "tail"], default=None,
                   help="long captions over 128 tokens: whole sentences that fit (default when rows have long_tok) or the hard cut")
    p.add_argument("--ema", type=float, default=0.9999)
    p.add_argument("--shift", type=float, default=2.8, help="timestep shift alpha for training and sampling")
    p.add_argument("--sample-shift", type=float, default=None,
                   help="shift for the filmstrip and the scored snapshots when it differs from the training one (default: --shift)")
    p.add_argument("--w-cos", type=float, default=1.0); p.add_argument("--w-disp", type=float, default=0.5)
    p.add_argument("--pos-scale", type=float, default=1.0, help="RoPE position scale (rope.freqs_2d)")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--val-every", type=int, default=500, help="fixed-input validation, EMA and raw weights (0 disables)")
    p.add_argument("--val-n", type=int, default=1000, help="rows in the fixed-input validation")
    p.add_argument("--film-every", type=int, default=1000, help="filmstrip at steps 0, 100, 250, 500 and every N (0 disables)")
    p.add_argument("--film", default="prompts/film512.tsv")
    p.add_argument("--health-every", type=int, default=100, help="per-group gradient, update and drift numbers (0 disables)")
    p.add_argument("--ckpt-every", type=int, default=2500)
    p.add_argument("--ema-snapshot-every", type=int, default=10000)
    p.add_argument("--eval-every", type=int, default=0, help="one process only: score the EMA in the loop as tinydit.evalckpt does")
    p.add_argument("--fid-every", type=int, default=10000, help="with --eval-every: FID/FD-DINOv2/object accuracy (0 disables)")
    p.add_argument("--fid-n", type=int, default=3000); p.add_argument("--eval-steps", type=int, default=20)
    p.add_argument("--cfg", type=float, default=4.0)
    p.add_argument("--novel", default="prompts/novel.txt")
    p.add_argument("--init", default=None, help="start model and EMA from these weights (.safetensors), fresh optimizer, step 0")
    p.add_argument("--resume", default=None, help="checkpoint to continue from if it exists (wins over --init)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--usd-per-hour", type=float, default=None); p.add_argument("--single-gpu-ips", type=float, default=None)
    p.add_argument("--expected-ips", type=float, default=None)
    p.add_argument("--grad-bf16", action="store_true", help="DDP: all-reduce gradients in bf16 (half the traffic; rounded)")
    p.add_argument("--drill", action="append", default=[], help="failure drill: same-seed | slow-data=MS | slow-rank=R:MS")
    a = p.parse_args()
    if a.sample_shift is None: a.sample_shift = a.shift

    # ---- processes: torchrun starts one per GPU and sets LOCAL_RANK; without it, one process as before ----------
    ddp = "LOCAL_RANK" in os.environ
    cuda = torch.cuda.is_available()
    local = int(os.environ.get("LOCAL_RANK", 0))
    dev = torch.device("cuda", local % torch.cuda.device_count()) if cuda else torch.device("cpu")
    if cuda: torch.cuda.set_device(dev)
    if ddp:   # nccl between GPUs; gloo on CPU, or for two ranks on one GPU (DDP_BACKEND=gloo), which nccl refuses
        backend = os.environ.get("DDP_BACKEND", "nccl" if cuda else "gloo")
        dist.init_process_group(backend, timeout=datetime.timedelta(minutes=30),   # rank 0 alone saves
                                **({"device_id": dev} if backend == "nccl" else {}))
    rank, world = (dist.get_rank(), dist.get_world_size()) if ddp else (0, 1)
    main0 = rank == 0
    if not main0: builtins.print = lambda *x, **k: None                          # one copy of every message
    drill = dict(d.partition("=")[::2] for d in a.drill)       # {"same-seed": "", "slow-data": "200", "slow-rank": "1:300"}
    dr = 0 if "same-seed" in drill else rank                    # the rank whose data and noise seeds this rank uses

    signal.signal(signal.SIGTERM, _sig); signal.signal(signal.SIGINT, _sig)
    torch.manual_seed(a.seed); random.seed(a.seed)               # the same initial weights on every rank
    out = os.path.join("out", "runs", a.run)
    if main0: os.makedirs(os.path.join(out, "film"), exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=cuda)

    C = BucketCache(a.cache, dev, models=a.models, long_mode=a.long_mode)
    lat_ch = AE.SPECS[a.ae]["ch"]
    mk = lambda: TinyDiT(latent_ch=lat_ch, ctx_dim=T.D_MODEL, pos_scale=a.pos_scale, **CONFIGS[a.config]).to(dev)
    model = mk()
    print(f"  model {a.config}: {model.n_params()/1e6:.1f}M params", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=cuda)
    if a.init:                                                   # strict: every key of the model, nothing else
        from safetensors.torch import load_file
        model.load_state_dict({k: v.float() for k, v in load_file(a.init).items()}, strict=True)
        print(f"  weights from {a.init}", flush=True)
    params = list(model.parameters())
    if main0:   # the run's starting weights, for the health numbers' drift; on the CPU
        w_init = [q.detach().to("cpu", copy=True) for q in params]
        if cuda: w_init = [w.pin_memory() for w in w_init]
        groups = [group_of(n) for n, _ in model.named_parameters()]
    ema = EMA(model, a.ema) if main0 else None
    step0, seen, secs0 = 0, 0, 0.0
    resume = a.resume and os.path.exists(a.resume)
    if resume:
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        assert ck["config"].get("pos_scale", 1.0) == a.pos_scale, "--pos-scale differs from the checkpoint's"
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step0 = ck["step"]
        seen, secs0 = ck.get("seen", step0 * a.bs * a.accum * world), ck.get("secs", 0.0)    # secs: the run's clock goes on
        if main0: ema.load_state_dict(ck["ema"], dev)
        del ck
        print(f"  resumed from {a.resume} at step {step0}", flush=True)
    emodel = mk().eval().requires_grad_(False)                   # every rank's eval copy: rank 0's EMA, broadcast
    if not a.no_compile:   # one graph per bucket shape (5) plus val/eval variants; default limit is 8
        for attr in ("recompile_limit", "cache_size_limit"):
            if hasattr(torch._dynamo.config, attr): setattr(torch._dynamo.config, attr, 64)
    # DDP wraps the model once; compiling the wrapper lets dynamo split the graph at the gradient buckets so each
    # bucket's all-reduce overlaps the rest of the backward.
    dmodel = DDP(model, device_ids=[dev.index] if cuda else None, gradient_as_bucket_view=True, bucket_cap_mb=25) if ddp else model
    if ddp and a.grad_bf16:
        from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
        dmodel.register_comm_hook(None, default_hooks.bf16_compress_hook)
    net = dmodel if a.no_compile else torch.compile(dmodel, dynamic=False)
    t_mean = flow.shift_mean(a.shift)
    gbs = a.bs * a.accum * world
    if ddp and a.eval_every:
        print("  DDP: no scoring in the loop; score EMA snapshots with tinydit.evalckpt", flush=True); a.eval_every = 0
    VAL = []
    if a.val_every:   # frozen in the run directory at the first start: a resume scores the same inputs if rows were added
        vp = os.path.join(out, "val_set.json")
        VAL = json.load(open(vp)) if os.path.exists(vp) else C.fixed_val(a.val_n)
        assert all(C.rows[x["b"]][x["i"]].get("id", x["i"]) == x["id"] for x in VAL), f"{vp}: its rows moved in the cache"
        if main0 and not os.path.exists(vp): json.dump(VAL, open(vp + ".tmp", "w")); os.replace(vp + ".tmp", vp)
    vsrc = sorted({x["src"] for x in VAL}); vppl = C.has_ppl
    FILM = film_prompts(a.film, C.res) if a.film_every else []
    null_ctx, null_msk = C.null()

    # ---- rank 0: run files ----------------------------------------------------------------------------------
    if main0:   # rewritten at every start with this command's settings; a resume keeps the first start's time and
        mp = os.path.join(out, "meta.json")    # the figures it does not give again
        old = json.load(open(mp)) if resume and os.path.exists(mp) else {}
        meta = {"run": a.run, "config": vars(a), "params_m": round(model.n_params() / 1e6, 1),
                "buckets": {b: C.buckets[b] for b in C.names}, "res": C.res, "world": world, "bs": a.bs, "accum": a.accum,
                "global_bs": gbs, "steps": a.steps, "usd_per_hour": a.usd_per_hour, "single_gpu_ips": a.single_gpu_ips,
                "expected_ips": a.expected_ips, "started": old.get("started", int(time.time())), "weights": C.weights,
                "p_long": a.p_long, "cfg_drop": a.cfg_drop}
        for k in ("usd_per_hour", "single_gpu_ips", "expected_ips"):
            if meta[k] is None: meta[k] = old.get(k)
        json.dump(meta, open(mp + ".tmp", "w"), indent=1); os.replace(mp + ".tmp", mp)
        # Prompts for tinydit.evalckpt, frozen in the run directory so every scoring uses identical prompts even if
        # the cache changes (rows appended later). Created on first use, never rewritten.
        ep_path = os.path.join(out, "eval_prompts.json")
        EP = json.load(open(ep_path)) if os.path.exists(ep_path) else {}
        if "grid" not in EP: EP["grid"] = C.val_prompts(4, rng_seed=7)
        if "fid" not in EP: EP["fid"] = C.val_prompts(max(1, a.fid_n // len(C.names)), rng_seed=11)
        EP = {k: [tuple(x) for x in v] for k, v in EP.items() if k in ("grid", "fid")}
        json.dump(EP, open(ep_path, "w"))
        mf = open(os.path.join(out, "metrics.jsonl"), "a")
    def log(**kw): mf.write(json.dumps(kw) + "\n"); mf.flush()
    if main0: log(step=step0, event="resume" if resume else "start")

    from .sample import generate, decode_chunked
    _ae = []
    def ae():   # the autoencoder, loaded on each rank at its first filmstrip
        if not _ae: _ae.append(AE.load(a.ae, os.path.join(a.models, a.ae), dev))
        return _ae[0]

    @torch.no_grad()
    def load_ema():   # every rank's eval copy <- rank 0's EMA
        if main0: emodel.load_state_dict(ema.copy_to(model))
        if world > 1:
            for v in emodel.state_dict().values(): dist.broadcast(v, 0)

    @torch.no_grad()
    def validate(step):
        """Fixed-input validation, a collective: each rank scores its share of the rows (every world-th) with the
        raw and the EMA weights; per-sample MSE is summed into slots (all, timestep bin, source, people or not) and
        the sums are all-reduced. Same rows, captions, noise and timesteps in every run and at every step."""
        load_ema()
        K = 11 + len(vsrc) + 2
        acc = torch.zeros(2, 2, K, device=dev)                   # [raw | ema] x [sum | count] x slot
        for ch, z, e, t, ctx, msk in C.fixed_val_batches(VAL[rank::world]):
            slots = torch.tensor([[0, 1 + min(int(x["t"] * 10), 9), 11 + vsrc.index(x["src"]), 11 + len(vsrc) + (0 if x["ppl"] else 1)]
                                  for x in ch], device=dev).flatten()
            for m, mdl in enumerate((model, emodel)):
                with torch.autocast(**amp):
                    per = flow.loss(mdl, z, ctx, msk, t=t, e=e, w_cos=0, w_disp=0)[2].float()
                acc[m, 0].index_add_(0, slots, per.repeat_interleave(4)); acc[m, 1].index_add_(0, slots, torch.ones(slots.numel(), device=dev))
        if world > 1: dist.all_reduce(acc)
        if not main0: return
        mean = (acc[:, 0] / acc[:, 1]).tolist(); cnt = acc[:, 1].tolist()
        f = lambda m, k: round(mean[m][k], 5) if cnt[m][k] else None
        V = {}
        for m, name in enumerate(("raw", "ema")):
            V[name] = {"loss": f(m, 0), "t": [f(m, 1 + k) for k in range(10)], "src": {s: f(m, 11 + i) for i, s in enumerate(vsrc)}}
            if vppl: V[name].update(ppl=f(m, 11 + len(vsrc)), noppl=f(m, 12 + len(vsrc)))
        log(step=step, val=V)
        print(f"    val {step}: ema {V['ema']['loss']} raw {V['raw']['loss']}", flush=True)

    @torch.no_grad()
    def film(step):
        """The filmstrip, a collective: each rank samples its share of the prompts with the EMA weights, one prompt at
        a time with its own seed (an image does not depend on how prompts are split over ranks); rank 0 writes them."""
        from PIL import Image
        load_ema(); mine = []
        for f in FILM[rank::world]:
            ctx, msk = C.text_for([f["text"]])
            z = generate(emodel, ctx, msk, null_ctx, null_msk, lat_ch, f["h"] // 8, f["w"] // 8, a.eval_steps, a.cfg, f["seed"], a.sample_shift, dev)
            buf = io.BytesIO(); Image.fromarray(decode_chunked(ae(), z, C.mean, C.std)[0].transpose(1, 2, 0)).save(buf, "JPEG", quality=90)
            mine.append((f["i"], buf.getvalue()))
        got = [None] * world if main0 else None
        if world > 1: dist.gather_object(mine, got, dst=0)
        else: got = [mine]
        if not main0: return
        d = os.path.join(out, "film", str(step)); os.makedirs(d, exist_ok=True)
        for i, jpg in (x for r in got for x in r): open(os.path.join(d, f"{i}.jpg"), "wb").write(jpg)
        ip = os.path.join(out, "film", "index.json")
        idx = json.load(open(ip)) if os.path.exists(ip) else {"steps": []}
        idx.update(prompts=FILM, steps=sorted(set(idx["steps"]) | {step}),
                   sampler={"steps": a.eval_steps, "cfg": a.cfg, "shift": a.sample_shift, "pos_scale": a.pos_scale})
        json.dump(idx, open(ip + ".tmp", "w")); os.replace(ip + ".tmp", ip)
        log(step=step, event="film", file=f"film/{step}/")

    @torch.no_grad()
    def health(gsq, before):   # rank 0: per group gradient norm, |update| / |weight| of this step, drift from the start
        s = {}
        for g, q, g2, wb, w0 in zip(groups, params, gsq, before, w_init):
            w0 = w0.to(dev, non_blocking=True)
            s[g] = s.get(g, 0) + torch.stack([g2, (q - wb).abs().sum(), q.abs().sum(), (q - w0).pow(2).sum(), w0.pow(2).sum()])
        return {g: {"gnorm": round(float(v[0].sqrt()), 5), "upd": float(v[1] / v[2]), "dist": round(float((v[3] / v[4]).sqrt()), 6)}
                for g, v in s.items()}

    def save_full(step):
        tmp = os.path.join(out, "ckpt_last.pt.tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "ema": ema.state_dict(),
                    "step": step, "seen": seen, "secs": time.time() - t0, "config": vars(a)}, tmp)
        os.replace(tmp, os.path.join(out, "ckpt_last.pt"))
        log(step=step, event="checkpoint", file="ckpt_last.pt")

    def save_ema(step):
        from safetensors.torch import save_file
        fn = f"ema_{step:07d}.safetensors"
        save_file(ema.bf16_state(), os.path.join(out, fn),
                  metadata={"step": str(step), "seen": str(seen), "config": a.config, "pos_scale": str(a.pos_scale)})
        log(step=step, event="ema_snapshot", file=fn)

    def score(step):   # one process only (--eval-every): the scorer's evaluation in the loop, EMA weights
        from .evalckpt import score as sc
        novel = [l.strip() for l in open(a.novel) if l.strip()] if os.path.exists(a.novel) else []
        load_ema()
        rec = sc(emodel, C, ae(), EP, novel, out, step, seen, lat_ch, a.eval_steps, a.cfg, a.sample_shift,
                 do_fid=bool(a.fid_every) and step % a.fid_every == 0)
        print("    eval " + " ".join(f"{k}={v:.3f}" for k, v in rec.items() if isinstance(v, float)), flush=True)

    def gather(x):   # (K,) on every rank -> (world, K)
        if world == 1: return x[None]
        xs = [torch.empty_like(x) for _ in range(world)]; dist.all_gather(xs, x); return torch.stack(xs)

    def agree(flag):   # every rank must leave the loop at the same step, or the others wait in the next all-reduce
        if world == 1: return flag
        t = torch.tensor([float(flag)], device=dev); dist.all_reduce(t, op=dist.ReduceOp.MAX); return t.item() > 0

    film_at = lambda s: a.film_every and (s in (100, 250, 500) or s % a.film_every == 0)
    if step0 == 0:                                               # before the first update
        if a.val_every: validate(0)
        if a.film_every: film(0)
    # bucket stream: alike on every rank, seeded from the start step so a resumed run agrees too; rows, captions,
    # noise and timesteps: per rank
    C.start(a.bs, a.cfg_drop, a.p_long, bucket_seed=[a.seed, step0], row_seed=[a.seed, step0, 1 + dr],
            slow_ms=float(drill.get("slow-data", 0)))
    torch.manual_seed(int(np.random.SeedSequence([a.seed, step0, 1 + dr]).generate_state(1)[0]))
    slow_r, _, slow_ms = drill.get("slow-rank", "-1:0").partition(":")
    slow_s = float(slow_ms) / 1e3 if int(slow_r) == rank else 0.0
    print(f"  train {C.n_train:,} rows, held out {C.n_val:,} | {a.steps} steps, {world} x bs {a.bs} x accum {a.accum} = "
          f"global batch {gbs}, lr {a.lr}, shift {a.shift} -> {out}" + (f" | drills {drill}" if drill else ""), flush=True)
    model.train(); tw = time.time(); t0 = tw - secs0; seen_w = 0; acc = {}; nacc = nstep = 0; stopped = False
    for step in range(step0, a.steps):
        timed = (step + 1) % a.log_every == 0
        healthy = main0 and a.health_every and (step + 1) % a.health_every == 0
        P = Phases(timed, cuda)
        for g in opt.param_groups: g["lr"] = lr_at(step, a.lr, a.warmup, a.steps, a.decay_start if a.decay_start >= 0 else None)
        opt.zero_grad(set_to_none=True)
        for k in range(a.accum):
            b, z, toks = C.get();                         P.lap("wait")
            ctx, msk = C.encode(toks, z.shape[0]);        P.lap("text")
            if slow_s: time.sleep(slow_s)                 # --drill slow-rank: this rank starts its forward late
            with dmodel.no_sync() if ddp and k < a.accum - 1 else contextlib.nullcontext():   # sync on the last only
                with torch.autocast(**amp):
                    l, tt, per, parts = flow.loss(net, z, ctx, msk, t_mean=t_mean, w_cos=a.w_cos, w_disp=a.w_disp)
                P.lap("fwd")
                (l / a.accum).backward()                  # under DDP: averages the gradient over ranks, bucket by bucket
                P.lap("bwd")
            with torch.no_grad():                         # running sums stay on the GPU: a normal step never waits for it
                ib = (tt.float() * 10).long().clamp(0, 9)
                for n, v in {"loss": l, **{"loss_" + n: v for n, v in parts.items()},
                             "t_sum": torch.zeros(10, device=dev).index_add_(0, ib, per.float()),
                             "t_n": torch.zeros(10, device=dev).index_add_(0, ib, torch.ones_like(per, dtype=torch.float))}.items():
                    acc[n] = acc.get(n, 0) + v.detach().float()
            nacc += 1
        if healthy: gsq = [q.grad.float().pow(2).sum() for q in params]; before = [q.detach().clone() for q in params]
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)       # the same averaged gradient on every rank
        opt.step()
        if main0: ema.update(model)
        P.lap("opt")
        acc["gn"] = acc.get("gn", 0) + gn.detach().float(); acc["clip"] = acc.get("clip", 0) + (gn > 1.0).float()
        seen += gbs; seen_w += gbs; nstep += 1
        if healthy: log(step=step + 1, health=health(gsq, before)); del gsq, before
        if timed:   # every rank's sums and step split; rank 0 logs the window
            names = [n for n in acc if n.startswith("loss")]
            mem = torch.cuda.max_memory_allocated(dev) / 2**30 if cuda else 0.0
            mine = torch.cat([torch.stack([acc[n] for n in names]), acc["t_sum"], acc["t_n"],
                              torch.tensor([*P.ms.values(), C.prep_ms, mem, C.names.index(b)], device=dev)])
            allr = gather(mine).cpu(); L = len(names)
            r = allr[:, L + 20:]                                                     # per rank: phases, prep, mem, bucket
            if main0:
                now = time.time(); tsum, tn = allr[:, L:L + 10].sum(0), allr[:, L + 10:L + 20].sum(0)
                rec = {n: float(allr[:, i].mean()) / nacc for i, n in enumerate(names)}
                rec.update(gnorm=float(acc["gn"]) / nstep, clip_frac=float(acc["clip"]) / nstep, lr=opt.param_groups[0]["lr"],
                           ips=seen_w / (now - tw), secs=now - t0, seen=seen, bucket=b,
                           loss_t=[round(float(s / n), 5) if n else None for s, n in zip(tsum, tn)],
                           rank_ms={"wait": r[:, 0], "text": r[:, 1], "fwd_bwd": r[:, 2] + r[:, 3], "opt": r[:, 4]},
                           rank_fwd_ms=r[:, 2], rank_prep_ms=r[:, 5], rank_mem_gb=r[:, 6],
                           rank_loss=allr[:, 0] / nacc, data=C.take_mix())
                for k_ in ("rank_fwd_ms", "rank_prep_ms", "rank_mem_gb", "rank_loss"): rec[k_] = [round(float(x), 4) for x in rec[k_]]
                rec["rank_ms"] = {k_: [round(float(x), 1) for x in v] for k_, v in rec["rank_ms"].items()}
                if len(set(r[:, 7].tolist())) > 1:
                    rec["rank_bucket"] = [C.names[int(x)] for x in r[:, 7]]; print("    WARNING: ranks ran different buckets", flush=True)
                log(step=step + 1, **rec)
                print(f"    step {step+1:>7} loss {rec['loss']:.4f} (mse {rec.get('loss_mse', 0):.4f}) gn {rec['gnorm']:.2f} "
                      f"{rec['ips']:.0f} img/s [{b}] step ms {max(sum(x) for x in r[:, :5].tolist()):.0f}", flush=True)
            acc = {}; nacc = nstep = 0; tw = time.time(); seen_w = 0
        t_ev = time.time()                                # evaluation and saving: kept out of the window's img/s
        if a.val_every and (step + 1) % a.val_every == 0: validate(step + 1)
        if film_at(step + 1): film(step + 1)
        if main0:
            if (step + 1) % a.ckpt_every == 0: save_full(step + 1)
            if a.ema_snapshot_every and (step + 1) % a.ema_snapshot_every == 0: save_ema(step + 1)
            if a.eval_every and (step + 1) % a.eval_every == 0: score(step + 1)
        tw += time.time() - t_ev
        stop = STOP if world == 1 else (step + 1) % 10 == 0 and agree(STOP)    # ranks decide together every 10 steps
        if stop:
            if main0: save_full(step + 1); log(step=step + 1, event="stop")
            print(f"[stopped] checkpoint at step {step+1}", flush=True); stopped = True; break
    if main0 and not stopped:                                    # the last step's files, unless the loop just wrote them
        if a.steps % a.ckpt_every: save_full(a.steps)
        if not (a.ema_snapshot_every and a.steps % a.ema_snapshot_every == 0): save_ema(a.steps)
        log(step=a.steps, event="stop", done=True)
    if ddp: dist.barrier(); dist.destroy_process_group()
    print("done", flush=True)


if __name__ == "__main__":
    main()
