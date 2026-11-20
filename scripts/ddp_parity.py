"""Gradient parity of the DDP step: one process on 2B samples against two DDP ranks on B each.

With the same weights, batch, noise and timesteps, the gradient after DDP's all-reduce must equal the single
process's gradient up to float summation order (about 1e-6 of its norm in fp32): the MSE and cosine terms are means
over samples and DDP averages the ranks' means. The dispersive term is computed per rank over that rank's samples
(flow.loss), so with w_disp > 0 the two differ by a real amount, which this prints. The accum rows split each
rank's B into micro-batches with no_sync() on all but the last, as train.py --accum does.

    torchrun --nproc-per-node 2 scripts/ddp_parity.py                                 # CPU, gloo, tiny model
    DDP_BACKEND=gloo torchrun --nproc-per-node 2 scripts/ddp_parity.py --device cuda  # two ranks on one GPU
    torchrun --nproc-per-node 2 scripts/ddp_parity.py --device cuda                   # two GPUs, nccl
    torchrun --nproc-per-node 8 scripts/ddp_parity.py --device cuda --compile --grad-bf16  # bf16 all-reduce: nccl only
fp32, no autocast. --compile compiles both sides (expect a looser match: the DDP graph is split at its buckets).
"""
from __future__ import annotations
import argparse, contextlib, copy, os, sys
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from tinydit import flow                                       # noqa: E402
from tinydit.model import TinyDiT                              # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu"); p.add_argument("--B", type=int, default=4, help="samples per rank")
    p.add_argument("--grid", type=int, default=8, help="latent side"); p.add_argument("--steps", type=int, default=3)
    p.add_argument("--dim", type=int, default=64); p.add_argument("--depth", type=int, default=6); p.add_argument("--heads", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--compile", action="store_true")
    p.add_argument("--grad-bf16", action="store_true", help="all-reduce in bf16, as train.py --grad-bf16")
    a = p.parse_args()
    cuda = a.device == "cuda"
    local = int(os.environ["LOCAL_RANK"])
    dev = torch.device("cuda", local % torch.cuda.device_count()) if cuda else torch.device("cpu")
    if cuda: torch.cuda.set_device(dev)
    backend = os.environ.get("DDP_BACKEND", "nccl" if cuda else "gloo")
    dist.init_process_group(backend, **({"device_id": dev} if backend == "nccl" else {}))
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    C, L, D, B, N = 32, 16, 64, a.B, a.B * world

    torch.manual_seed(0)
    m0 = TinyDiT(latent_ch=C, ctx_dim=D, dim=a.dim, depth=a.depth, heads=a.heads)
    with torch.no_grad():   # off the zero-output start (zero-initialised output layers), where the cosine term's
        for q in m0.parameters(): q.add_(torch.randn_like(q) * 0.02)     # gradient is ~1/eps and swamps the rest
    init = m0.to(dev).state_dict()
    if rank == 0:
        print(f"ddp parity: {world} ranks x B {B} against one process on {N}, {dev.type} fp32, backend {backend}, "
              f"{'compiled' if a.compile else 'eager'}, model dim {a.dim} depth {a.depth}"
              + (", gradients all-reduced in bf16" if a.grad_bf16 else ""), flush=True)

    def batch(s):   # the same full batch on every rank, from a CPU generator
        g = torch.Generator().manual_seed(100 + s)
        z = torch.randn(N, C, a.grid, a.grid, generator=g); e = torch.randn(N, C, a.grid, a.grid, generator=g)
        t = torch.sigmoid(torch.randn(N, generator=g)); ctx = torch.randn(N, L, D, generator=g)
        msk = torch.rand(N, L, generator=g) > 0.3; msk[:, 0] = True
        return [x.to(dev) for x in (z, ctx, msk, t, e)]

    def run(w_disp, accum):
        ref = TinyDiT(latent_ch=C, ctx_dim=D, dim=a.dim, depth=a.depth, heads=a.heads).to(dev); ref.load_state_dict(init)
        mine = copy.deepcopy(ref)
        dm = DDP(mine, device_ids=[dev.index] if cuda else None, gradient_as_bucket_view=True, bucket_cap_mb=25)
        if a.grad_bf16:
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
            dm.register_comm_hook(None, default_hooks.bf16_compress_hook)
        f_ref, f_ddp = (torch.compile(ref), torch.compile(dm)) if a.compile else (ref, dm)
        o_ref = torch.optim.AdamW(ref.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
        o_ddp = torch.optim.AdamW(mine.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
        kw = dict(w_cos=1.0, w_disp=w_disp)
        for s in range(a.steps):
            z, ctx, msk, t, e = batch(s)
            o_ref.zero_grad(set_to_none=True)
            flow.loss(f_ref, z, ctx, msk, t=t, e=e, **kw)[0].backward()                 # one process, all N samples
            o_ddp.zero_grad(set_to_none=True)
            mb = B // accum
            for k in range(accum):                                                       # this rank's B, in micro-batches
                sl = slice(rank * B + k * mb, rank * B + (k + 1) * mb)
                with dm.no_sync() if k < accum - 1 else contextlib.nullcontext():
                    (flow.loss(f_ddp, z[sl], ctx[sl], msk[sl], t=t[sl], e=e[sl], **kw)[0] / accum).backward()
            if s == 0:
                g1 = [p.grad for p in ref.parameters()]; g2 = [p.grad for p in mine.parameters()]
                gdiff = max(float((x - y).abs().max()) for x, y in zip(g1, g2))
                gnorm = float(torch.sqrt(sum((x.double() ** 2).sum() for x in g1)))
            o_ref.step(); o_ddp.step()
        w0 = dict(init); wr = ref.state_dict(); wd = mine.state_dict()
        wdiff = max(float((wr[k] - wd[k]).abs().max()) for k in wr)
        upd = max(float((wr[k] - w0[k]).abs().max()) for k in wr)
        l2 = lambda xs: float(torch.sqrt(sum((x.double() ** 2).sum() for x in xs)))
        rel = l2([wr[k] - wd[k] for k in wr]) / l2([wr[k] - w0[k] for k in wr])
        if rank == 0:   # AdamW's first step is sign descent, so a gradient element near zero can flip its update:
            # the max-element weight error is the strict view, the L2 one the typical view
            print(f"  w_disp {w_disp:<4} accum {accum}: gradient max|diff| {gdiff:.3e} / norm {gnorm:.3e} = {gdiff / gnorm:.2e}"
                  f" | weights after {a.steps} AdamW steps: max|diff| / max|update| = {wdiff / upd:.2e},"
                  f" ||diff|| / ||update|| = {rel:.2e}", flush=True)

    for w_disp, accum in ((0.0, 1), (0.5, 1), (0.0, 2)):
        run(w_disp, accum)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
