"""AdaLN-zero blocks shared by the World and Action DiTs.

MLP expansion 4 uses a gated MLP (up and gate both map to ``4 * width``).
With cross-attention and the input/output projections, that is the parameter
count measured for the S policy (0.094B on LIBERO).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from lajepa.models.masking import attend


def timestep_embedding(tau: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal embedding of a continuous timestep in ``[0, 1]``."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=tau.device, dtype=torch.float32) / half
    )
    args = tau.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
    emb = torch.cat([args.cos(), args.sin()], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class TimeEmbedder(nn.Module):
    def __init__(self, hidden_dim: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        return self.mlp(timestep_embedding(tau, self.freq_dim))


class AdaLNZero(nn.Module):
    def __init__(self, hidden_dim: int, chunks: int = 6):
        super().__init__()
        self.chunks = chunks
        self.proj = nn.Linear(hidden_dim, chunks * hidden_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, t_emb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.proj(t_emb).chunk(self.chunks, dim=-1)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def soft_clip(value: torch.Tensor, bound: float) -> torch.Tensor:
    """Identity near zero, saturating at ``±bound``.

    Applied to AdaLN shift/scale/gate. ``modulate`` multiplies the normalized
    input by ``1 + scale`` and the residual branches by ``gate``, so an unbounded
    modulation multiplies both the activations and their gradients. Because
    ``FinalHead`` normalizes its input, the loss is invariant to that growth and
    supplies no restoring force. ``bound * tanh(x / bound)`` leaves small values
    almost untouched (``bound / 4`` compresses by 2%) while giving a hard ceiling.
    """
    return bound * torch.tanh(value / bound)


def clip_token_norm(x: torch.Tensor, bound: float | None) -> torch.Tensor:
    """Cap each token's L2 norm at ``bound``; exactly the identity below it.

    The World DiT's timestep embedding is the one knob that scales every block's
    AdaLN at once, and its gain can grow without its Frobenius norm growing, so
    weight decay cannot restrain it. Measured on the failed joint run, the
    embedding norm fell from 8.4 to 1.9 over 25k steps and then jumped to 40 in
    under 900 steps, which took the raw AdaLN output from 19 to 144. Capping the
    norm removes that knob and leaves a checkpoint whose embedding is already
    below the cap bit-for-bit unchanged.
    """
    if bound is None:
        return x
    limit = float(bound)
    norm = x.float().norm(dim=-1, keepdim=True)
    return x * (limit / norm.clamp_min(limit)).to(x.dtype)


def bounded_squared_error(
    pred: torch.Tensor,
    target: torch.Tensor,
    max_error: float | None,
) -> torch.Tensor:
    """Element-wise squared error whose gradient stays bounded above ``max_error``.

    ``clamp_max`` on the squared error zeroes the gradient of exactly the
    elements that most need correcting. Above ``max_error`` this continues the
    quadratic into a linear tail, i.e. Huber with ``delta = sqrt(max_error)``:
    the value still grows with the residual while the gradient with respect to
    ``pred`` is capped at ``2 * sqrt(max_error)``. ``None`` keeps the plain
    squared error of the paper's Eq. (2).

    The tail is written as ``2 * sqrt(max_error) * |residual| - max_error``
    rather than ``2 * sqrt(max_error * error) - max_error``. The two agree in
    value, but the ``sqrt`` form has an infinite derivative at ``error == 0``,
    and ``torch.where`` still backpropagates through the branch it did not
    select, so ``0 * inf`` turned every exactly-solved element into a NaN
    gradient. The ``abs`` form has the constant derivative ``2 * sqrt(max_error)``
    everywhere. Exactly-solved elements are common under bf16, where a small
    residual underflows to zero.
    """
    residual = pred - target
    error = residual.pow(2)
    if max_error is None:
        return error
    limit = float(max_error)
    tail = 2.0 * math.sqrt(limit) * residual.abs() - limit
    return torch.where(error <= limit, error, tail)


class SelfAttention(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        qk_norm: bool = False,
        qk_scale: float = 1.0,
        attn_scale: bool = False,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim {hidden_dim} not divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.qk_norm = qk_norm
        self.use_attn_scale = attn_scale
        if qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim)
            self.k_norm = nn.RMSNorm(self.head_dim)
            self.logit_scale = nn.Parameter(torch.full((num_heads,), float(qk_scale)))
        if attn_scale:
            self.attn_logit_scale = nn.Parameter(torch.full((num_heads,), float(qk_scale)))

    def project(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, s, _ = x.shape
        qkv = self.qkv(x).view(b, s, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
            q = q * (self.logit_scale.view(1, 1, self.num_heads, 1) * math.sqrt(self.head_dim))
        elif self.use_attn_scale:
            q = q * self.attn_logit_scale.view(1, 1, self.num_heads, 1)
        return q, k, v

    def combine(self, attn_out: torch.Tensor) -> torch.Tensor:
        b, s, h, d = attn_out.shape
        return self.out_proj(attn_out.reshape(b, s, h * d))


class CrossAttention(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        qk_norm: bool = False,
        qk_scale: float = 1.0,
        attn_scale: bool = False,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim {hidden_dim} not divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.q = nn.Linear(hidden_dim, hidden_dim)
        self.kv = nn.Linear(hidden_dim, hidden_dim * 2)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.qk_norm = qk_norm
        self.use_attn_scale = attn_scale
        if qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim)
            self.k_norm = nn.RMSNorm(self.head_dim)
            self.logit_scale = nn.Parameter(torch.full((num_heads,), float(qk_scale)))
        if attn_scale:
            self.attn_logit_scale = nn.Parameter(torch.full((num_heads,), float(qk_scale)))

    def forward(self, x: torch.Tensor, cond: torch.Tensor, cond_keep: torch.Tensor | None) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.q(x).view(b, s, self.num_heads, self.head_dim)
        kv = self.kv(cond).view(b, cond.shape[1], 2, self.num_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
            q = q * (self.logit_scale.view(1, 1, self.num_heads, 1) * math.sqrt(self.head_dim))
        elif self.use_attn_scale:
            q = q * self.attn_logit_scale.view(1, 1, self.num_heads, 1)
        out = attend(q, k, v, cond_keep)
        return self.out_proj(out.reshape(b, s, -1))


class GatedMLP(nn.Module):
    def __init__(self, hidden_dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        inner = int(hidden_dim * mlp_ratio)
        self.up = nn.Linear(hidden_dim, inner)
        self.gate = nn.Linear(hidden_dim, inner)
        self.down = nn.Linear(inner, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class FinalHead(nn.Module):
    def __init__(self, hidden_dim: int, out_dim: int, use_norm: bool = True):
        super().__init__()
        self.use_norm = use_norm
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.modulation = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.proj = nn.Linear(hidden_dim, out_dim)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        shift, scale = self.modulation(t_emb).chunk(2, dim=-1)
        # ``use_norm=False`` makes the output scale with the residual stream, so
        # the loss can see and penalize residual growth. With the LayerNorm the
        # loss is invariant to that scale and supplies no restoring force, which
        # is what let the future stream run away.
        hidden = self.norm(x) if self.use_norm else x
        return self.proj(modulate(hidden, shift, scale))


def init_linear_(module: nn.Module) -> None:
    for submodule in module.modules():
        if isinstance(submodule, nn.Linear):
            nn.init.xavier_uniform_(submodule.weight)
            if submodule.bias is not None:
                nn.init.zeros_(submodule.bias)
