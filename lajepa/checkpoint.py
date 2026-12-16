"""Checkpoint loading across the observation-modulation change.

``WorldBlock.obs_mod`` replaced the observation stream's ``ada(world.time(0))``
product. ``world.time(0)`` is constant, so that product is a constant vector per
block and is reproduced exactly here from a pre-decoupling checkpoint.

Without this, ``load_state_dict(strict=False)`` would leave ``obs_mod`` at zero,
which zeroes the observation gates and reproduces the gradient deadlock recorded
in ``LA-JEPA失败分析报告20261129.md``. ``LaJEPAPolicy.from_checkpoint`` loads
strictly, so it would simply fail instead.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from lajepa.models.layers import timestep_embedding

OBS_MOD_PREFIX = "world.blocks."
OBS_MOD_SUFFIX = ".obs_mod"


def _bias(state: dict[str, torch.Tensor], key: str) -> torch.Tensor | None:
    value = state.get(key)
    return None if value is None else value.float()


def _time_embedding_at_zero(
    state: dict[str, torch.Tensor],
    freq_dim: int,
    device: torch.device,
) -> torch.Tensor | None:
    """``world.time(0)`` evaluated from a state dict's own time-embedder weights."""
    first = state.get("world.time.mlp.0.weight")
    second = state.get("world.time.mlp.2.weight")
    if first is None or second is None:
        return None
    with torch.no_grad():
        embedding = timestep_embedding(torch.zeros(1, device=device, dtype=torch.float32), freq_dim)
        hidden = F.silu(F.linear(embedding, first.float(), _bias(state, "world.time.mlp.0.bias")))
        return F.linear(hidden, second.float(), _bias(state, "world.time.mlp.2.bias"))


def migrate_obs_modulation(state: dict[str, torch.Tensor], reference: nn.Module) -> list[str]:
    """Add the ``obs_mod`` entries a pre-decoupling state dict is missing.

    ``reference`` supplies the block count and the time-embedder width; only its
    structure is read, never its weights. ``state`` is modified in place and the
    derived keys are returned. Works for both ``model`` and ``ema`` state dicts.
    """
    world = getattr(reference, "world", None)
    blocks = getattr(world, "blocks", None)
    time_embedder = getattr(world, "time", None)
    if blocks is None or time_embedder is None:
        return []
    freq_dim = int(getattr(time_embedder, "freq_dim", 256))
    derived: list[str] = []
    t0: torch.Tensor | None = None
    for index in range(len(blocks)):
        key = f"{OBS_MOD_PREFIX}{index}{OBS_MOD_SUFFIX}"
        if key in state:
            continue
        weight = state.get(f"{OBS_MOD_PREFIX}{index}.ada.proj.weight")
        if weight is None:
            continue
        if t0 is None:
            t0 = _time_embedding_at_zero(state, freq_dim, weight.device)
            if t0 is None:
                return derived
        bias = state.get(f"{OBS_MOD_PREFIX}{index}.ada.proj.bias")
        with torch.no_grad():
            chunks = F.linear(t0, weight.float(), None if bias is None else bias.float())
        # AdaLNZero chunks its output into 6 groups of hidden_dim along the last
        # axis, which is exactly the [6, hidden_dim] layout obs_mod expects.
        state[key] = chunks.view(6, -1).to(dtype=weight.dtype).clone()
        derived.append(key)
    return derived


def load_state_with_migration(
    model: nn.Module,
    state: dict[str, torch.Tensor],
    *,
    strict: bool = True,
    verbose: bool = True,
):
    """``load_state_dict`` that first derives any missing ``obs_mod`` tensors."""
    state = dict(state)
    derived = migrate_obs_modulation(state, model)
    if derived and verbose:
        print(
            f"checkpoint migration: derived {len(derived)} obs_mod tensors from ada.proj(time(0))",
            flush=True,
        )
    return model.load_state_dict(state, strict=strict)


def remap_optimizer_state(
    saved: dict,
    saved_names: list[str],
    current_names: list[str],
) -> dict:
    """Reorder a saved AdamW state dict onto the current parameter order.

    ``Optimizer.state_dict`` keys its state by flat parameter index, so inserting a
    parameter silently shifts every following entry onto the wrong tensor.
    Mapping by name keeps a resume exact.
    """
    if len(saved_names) != len(current_names) or set(saved_names) != set(current_names):
        raise ValueError("saved optimizer parameter names do not match the current model")
    target = {name: index for index, name in enumerate(current_names)}
    mapping = {old: target[name] for old, name in enumerate(saved_names)}
    groups = []
    cursor = 0
    for group in saved["param_groups"]:
        count = len(group["params"])
        groups.append({**group, "params": [mapping[cursor + offset] for offset in range(count)]})
        cursor += count
    state = {mapping[int(key)]: value for key, value in saved["state"].items()}
    return {"state": state, "param_groups": groups}
