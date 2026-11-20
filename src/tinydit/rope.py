"""2D axial rotary position embeddings.

RoPE derives position from (row, col) arithmetically, so a trained model runs at
any H×W grid with no new parameters. That is what keeps aspect-ratio bucketing and
resolution changes cheap later; learned absolute embeddings would lock the model
to one token count forever.

head_dim is split in half (the standard rotate-half convention). That half is then
split again between the row and column axes, so head_dim must be divisible by 4.
"""
from __future__ import annotations
import torch


def freqs_2d(h: int, w: int, head_dim: int, theta: float = 10000.0,
             device=None, dtype=torch.float32, scale: float = 1.0):
    """-> cos, sin each (h*w, head_dim//2). `scale` multiplies the (row, col) positions: a model trained on
    a 16-wide grid and continued on a 32-wide one can keep every distance in the range it has seen with
    scale=0.5, at the price of neighbours sitting half a step apart. A sequence of head_dim//4 factors scales each
    frequency on its own: the high frequencies are periodic within a few tokens and carry "which neighbour",
    so they can stay at 1.0, while the low frequencies carry "where in the picture" and take the 0.5."""
    assert head_dim % 4 == 0, "head_dim must be divisible by 4 for 2D RoPE"
    n_ax = head_dim // 4                                   # freq pairs per axis
    inv = 1.0 / (theta ** (torch.arange(n_ax, device=device, dtype=torch.float32) / n_ax))
    if not isinstance(scale, (int, float)):                # one factor per frequency pair, highest frequency first
        inv = inv * torch.as_tensor(scale, device=device, dtype=torch.float32); scale = 1.0
    y = torch.arange(h, device=device, dtype=torch.float32) * scale
    x = torch.arange(w, device=device, dtype=torch.float32) * scale
    fy = torch.outer(y, inv)[:, None, :].expand(h, w, n_ax)     # (h,w,n_ax)
    fx = torch.outer(x, inv)[None, :, :].expand(h, w, n_ax)
    f = torch.cat([fy, fx], dim=-1).reshape(h * w, 2 * n_ax)    # (N, head_dim//2)
    return f.cos().to(dtype), f.sin().to(dtype)


def apply(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """t: (B, heads, N, head_dim); cos/sin: (N, head_dim//2)"""
    a, b = t.chunk(2, dim=-1)
    cos = cos.to(t.dtype)[None, None]
    sin = sin.to(t.dtype)[None, None]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)
