"""World DiT: observation tokens and noised future-feature tokens.

Token reduction is pluggable. Mean pooling (LIBERO) keeps the V-JEPA channel
count, so it can also be applied when the feature store is written. Patch
grouping (RoboTwin) concatenates each neighborhood and therefore needs the
full-resolution store; the wider per-factor projections are what move S/B/L
from 0.10/0.34/1.14B on LIBERO to 0.11/0.37/1.17B on RoboTwin.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from lajepa.models.layers import (
    AdaLNZero,
    CrossAttention,
    FinalHead,
    GatedMLP,
    SelfAttention,
    TimeEmbedder,
    clip_token_norm,
    modulate,
    soft_clip,
)
from lajepa.models.masking import attend_future, attend_obs
from lajepa.models.rope import apply_rope, grid_coords


def reduce_grid(features: torch.Tensor, mode: str, factor: int) -> torch.Tensor:
    """``features`` is ``[B, T, H, W, D]``."""
    if mode == "identity" or factor == 1:
        return features
    b, t, h, w, d = features.shape
    if h % factor != 0 or w % factor != 0:
        raise ValueError(f"grid {(h, w)} is not divisible by reduction factor {factor}")
    view = features.view(b, t, h // factor, factor, w // factor, factor, d)
    if mode == "mean_pool":
        return view.mean(dim=(3, 5))
    if mode == "patch_group":
        grouped = view.permute(0, 1, 2, 4, 3, 5, 6).contiguous()
        return grouped.view(b, t, h // factor, w // factor, factor * factor * d)
    raise ValueError(f"unknown token reduction {mode!r}")


def input_dim(mode: str, feature_dim: int, factor: int) -> int:
    if mode in ("identity", "mean_pool"):
        return feature_dim
    if mode == "patch_group":
        return feature_dim * factor * factor
    raise ValueError(f"unknown token reduction {mode!r}")


class WorldBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float,
        qk_norm: bool = False,
        qk_scale: float = 1.0,
        attn_scale: bool = False,
        residual_norm: bool = False,
        residual_gate_init: float = 0.0,
        modulation_bound: float | None = None,
        stream_norm_cap: float | None = None,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.attn = SelfAttention(
            hidden_dim,
            num_heads,
            qk_norm=qk_norm,
            qk_scale=qk_scale,
            attn_scale=attn_scale,
        )
        self.norm_cross = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.cross = CrossAttention(
            hidden_dim,
            num_heads,
            qk_norm=qk_norm,
            qk_scale=qk_scale,
            attn_scale=attn_scale,
        )
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = GatedMLP(hidden_dim, mlp_ratio)
        self.ada = AdaLNZero(hidden_dim, chunks=6)
        # The observation stream is conditioned on a constant timestep, so its
        # AdaLN output is a constant vector. Holding it as a parameter rather than
        # recomputing ``ada(world.time(0))`` keeps the future loss from growing the
        # tau-dependent subspace of the shared weight. Measured on the 30k joint
        # checkpoint: with one shared ``ada`` the future branch reached scale 105
        # while the observation branch stayed at 0.71, because the tau=0 embedding
        # is nearly orthogonal to the tau>0 curve. ``ada`` now serves the future
        # stream only; ``obs_mod`` is derived exactly from old checkpoints by
        # ``lajepa.checkpoint.migrate_obs_modulation``.
        self.obs_mod = nn.Parameter(torch.zeros(6, hidden_dim))
        self.modulation_bound = None if modulation_bound is None else float(modulation_bound)
        # Per-token ceiling on the residual streams. The future loss is invariant
        # to this scale because FinalHead normalises its input, and every sublayer
        # reads its input through an affine-free LayerNorm, so the ceiling is
        # exactly the identity below it and bounds the stream outright above it.
        self.stream_norm_cap = None if stream_norm_cap is None else float(stream_norm_cap)
        self.residual_norm = residual_norm
        if residual_norm:
            self.norm_obs_out = nn.RMSNorm(hidden_dim, elementwise_affine=False)
            self.norm_fut_out = nn.RMSNorm(hidden_dim, elementwise_affine=False)
            gate = torch.full((hidden_dim,), float(residual_gate_init))
            self.residual_gate_obs = nn.Parameter(gate.clone())
            self.residual_gate_fut = nn.Parameter(gate.clone())

    def _modulation(self, chunks: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        if self.modulation_bound is None:
            return chunks
        return tuple(soft_clip(chunk, self.modulation_bound) for chunk in chunks)

    def forward(
        self,
        h_obs: torch.Tensor,
        h_fut: torch.Tensor,
        cond: torch.Tensor,
        cond_keep: torch.Tensor | None,
        t_emb: torch.Tensor | None,
        obs_cos: torch.Tensor,
        obs_sin: torch.Tensor,
        fut_cos: torch.Tensor,
        fut_sin: torch.Tensor,
        obs_keep: torch.Tensor | None,
        fut_keep: torch.Tensor | None,
        t_emb_fut: torch.Tensor | None = None,
    ):
        # ``t_emb`` is the observation-stream timestep. It is accepted for
        # call-site compatibility and ignored: the observation stream reads
        # ``obs_mod``, so ``tau_ctx`` can no longer change the observation keys
        # the Action DiT caches. That makes training and inference identical.
        has_future = h_fut.shape[1] > 0
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._modulation(
            self.obs_mod.unsqueeze(0).unbind(dim=1)
        )
        fut_chunks = None
        if has_future:
            t_fut = t_emb_fut if t_emb_fut is not None else t_emb
            if t_fut is None:
                raise ValueError("future tokens need a timestep embedding")
            fut_chunks = self._modulation(self.ada(t_fut))

        def project(h, cos, sin, shift, scale):
            q, k, v = self.attn.project(modulate(self.norm1(h), shift, scale))
            return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

        q_obs, k_obs, v_obs = project(h_obs, obs_cos, obs_sin, shift_msa, scale_msa)
        h_obs = h_obs + gate_msa.unsqueeze(1) * self.attn.combine(attend_obs(q_obs, k_obs, v_obs, obs_keep))
        if has_future:
            shift_msa_f, scale_msa_f, gate_msa_f, shift_mlp_f, scale_mlp_f, gate_mlp_f = fut_chunks
            q_fut, k_fut, v_fut = project(h_fut, fut_cos, fut_sin, shift_msa_f, scale_msa_f)
            mixed = attend_future(q_fut, k_obs, v_obs, k_fut, v_fut, obs_keep, fut_keep)
            h_fut = h_fut + gate_msa_f.unsqueeze(1) * self.attn.combine(mixed)
        h_obs = h_obs + self.cross(self.norm_cross(h_obs), cond, cond_keep)
        h_obs = h_obs + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(h_obs), shift_mlp, scale_mlp))
        if has_future:
            h_fut = h_fut + self.cross(self.norm_cross(h_fut), cond, cond_keep)
            h_fut = h_fut + gate_mlp_f.unsqueeze(1) * self.mlp(modulate(self.norm2(h_fut), shift_mlp_f, scale_mlp_f))
        if obs_keep is not None:
            h_obs = h_obs * obs_keep.unsqueeze(-1).to(dtype=h_obs.dtype)
        if fut_keep is not None and has_future:
            h_fut = h_fut * fut_keep.unsqueeze(-1).to(dtype=h_fut.dtype)
        if self.stream_norm_cap is not None:
            h_obs = clip_token_norm(h_obs, self.stream_norm_cap)
            if has_future:
                h_fut = clip_token_norm(h_fut, self.stream_norm_cap)
        if self.residual_norm:
            h_obs = h_obs + self.residual_gate_obs * (self.norm_obs_out(h_obs) - h_obs)
            if has_future:
                h_fut = h_fut + self.residual_gate_fut * (self.norm_fut_out(h_fut) - h_fut)
        return h_obs, h_fut, k_obs, v_obs


class CameraSlice:
    def __init__(self, start: int, end: int, channels: int, keep: torch.Tensor, flat: torch.Tensor):
        self.start = start
        self.end = end
        self.channels = channels
        self.keep = keep
        self.flat = flat


class WorldDiT(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        depth: int,
        num_heads: int,
        mlp_ratio: float,
        feature_dim: int,
        num_cameras: int,
        factors: list[int],
        reduction: str,
        qk_norm: bool = False,
        qk_scale: float = 1.0,
        attn_scale: bool = False,
        residual_norm: bool = False,
        residual_gate_init: float = 0.0,
        modulation_bound: float | None = None,
        stream_norm_cap: float | None = None,
        head_norm: bool = True,
    ):
        super().__init__()
        if len(factors) != num_cameras:
            raise ValueError("one reduction factor is required per camera")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.feature_dim = feature_dim
        self.factors = [int(f) for f in factors]
        self.reduction = reduction
        dims = sorted({input_dim(reduction, feature_dim, factor) for factor in self.factors})
        self.in_proj = nn.ModuleDict({str(dim): nn.Linear(dim, hidden_dim) for dim in dims})
        self.out_proj = nn.ModuleDict({str(dim): FinalHead(hidden_dim, dim, use_norm=head_norm) for dim in dims})
        self.cam_embed = nn.Parameter(torch.zeros(num_cameras, hidden_dim))
        self.obs_type = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.fut_type = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        nn.init.normal_(self.cam_embed, std=0.02)
        nn.init.normal_(self.obs_type, std=0.02)
        nn.init.normal_(self.fut_type, std=0.02)
        self.time = TimeEmbedder(hidden_dim)
        self.blocks = nn.ModuleList(
            [
                WorldBlock(
                    hidden_dim,
                    num_heads,
                    mlp_ratio,
                    qk_norm=qk_norm,
                    qk_scale=qk_scale,
                    attn_scale=attn_scale,
                    residual_norm=residual_norm,
                    residual_gate_init=residual_gate_init,
                    modulation_bound=modulation_bound,
                    stream_norm_cap=stream_norm_cap,
                )
                for _ in range(depth)
            ]
        )

    def pack(
        self,
        features: torch.Tensor,
        t0: int,
        cam_keep: torch.Tensor | None,
        grid_mask: torch.Tensor | None,
    ):
        """Reduce ``[B, C, T, H, W, D]`` without projecting it.

        Flow matching noising happens on these reduced features. ``project``
        maps them into the transformer afterwards.
        """
        keeps = []
        coords = []
        slices: list[CameraSlice] = []
        cursor = 0
        for camera, factor in enumerate(self.factors):
            reduced = reduce_grid(features[:, camera], self.reduction, factor)
            b, t, h, w, channels = reduced.shape
            flat = reduced.reshape(b, t * h * w, channels)
            if grid_mask is None:
                valid = features.new_ones(b, t, dtype=torch.bool)
            else:
                valid = grid_mask[:, camera]
            if cam_keep is not None:
                valid = valid & cam_keep[:, camera].unsqueeze(1)
            keep = valid[:, :, None, None].expand(b, t, h, w).reshape(b, t * h * w)
            keeps.append(keep)
            coords.append(grid_coords(t, h, w, t0, features.device))
            slices.append(CameraSlice(cursor, cursor + flat.shape[1], channels, keep, flat))
            cursor += flat.shape[1]
        cos, sin = self._rope(torch.cat(coords, dim=0))
        return slices, torch.cat(keeps, dim=1), cos, sin

    def project(self, slices: list[CameraSlice], type_embed: torch.Tensor) -> torch.Tensor:
        tokens = []
        for camera, item in enumerate(slices):
            hidden = self.in_proj[str(item.channels)](item.flat)
            tokens.append(hidden + self.cam_embed[camera] + type_embed)
        return torch.cat(tokens, dim=1)

    def predict(self, hidden: torch.Tensor, t_emb: torch.Tensor, slices: list[CameraSlice]) -> list[torch.Tensor]:
        outputs = []
        for item in slices:
            head = self.out_proj[str(item.channels)]
            outputs.append(head(hidden[:, item.start : item.end], t_emb))
        return outputs

    def _rope(self, coords: torch.Tensor):
        from lajepa.models.rope import rope_cos_sin

        return rope_cos_sin(coords, self.head_dim)
