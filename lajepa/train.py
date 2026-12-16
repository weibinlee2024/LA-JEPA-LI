"""DDP training with bf16, EMA, gradient clipping, and the Appendix B schedule.

Global batch is ``batch_size * world_size * grad_accum`` and must equal the
recipe's global batch (128 on LIBERO, 400 on RoboTwin). Matrix weights use
AdamW decay 0.01; biases, norms, and LoRA use decay 0. LoRA has its own
learning rate.
"""

from __future__ import annotations

import math
import os
from collections import deque
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from lajepa.checkpoint import migrate_obs_modulation, remap_optimizer_state
from lajepa.data.dataset import EpisodeWindowDataset, collate_windows
from lajepa.data.normalize import PercentileNormalizer, load_stats, save_stats
from lajepa.dropouts import apply_condition_dropout
from lajepa.ema import ModelEMA
from lajepa.models.encoders import FrozenT5, ObservationEncoder, encode_instructions
from lajepa.models.lajepa import LaJEPA
from lajepa.schedule import lora_lr_scale, policy_lr_scale


def run_training(cfg: DictConfig) -> None:
    distributed, rank, world, local_rank = _init_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    torch.manual_seed(int(cfg.seed) + rank)
    output = Path(cfg.output_dir)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, output / "config.yaml")
    model = build_model(cfg).to(device)
    if bool(cfg.recipe.get("freeze_world", False)):
        model.world.requires_grad_(False)
    if bool(cfg.recipe.get("freeze_action", False)):
        model.action.requires_grad_(False)
    stats = load_stats(cfg.data.stats_path) if cfg.data.get("stats_path") else None
    if stats and "features" in stats:
        model.feat_norm.load_stats(stats["features"])
    action_norm = PercentileNormalizer.from_state(stats["action"]) if stats else None
    state_norm = PercentileNormalizer.from_state(stats["state"]) if stats else None
    if action_norm is None or state_norm is None:
        raise FileNotFoundError(
            "data.stats_path must point at a stats file with action, state, and feature moments. "
            "Fit it with scripts/compute_norm_stats.py before training."
        )
    dataset = EpisodeWindowDataset(
        manifest=cfg.data.manifest,
        normalizer_action=action_norm,
        normalizer_state=state_norm,
        feature_store=cfg.data.get("feature_store"),
        cameras=list(cfg.data.cameras),
        image_size=int(cfg.data.image_size),
        horizon=int(cfg.model.horizon),
        temporal_encoding=str(cfg.data.temporal_encoding),
        augment=bool(cfg.recipe.augment) and bool(cfg.recipe.online_obs_encoder),
        vertical_fov_deg=float(cfg.data.vertical_fov_deg),
        return_images=bool(cfg.recipe.online_obs_encoder),
        lazy_hdf5=bool(cfg.data.get("lazy_hdf5", False)),
        validate_features=bool(cfg.data.get("validate_features", True)),
    )
    data_generator = torch.Generator()
    data_generator.manual_seed(int(cfg.get("data_seed", cfg.seed)))
    sampler = DistributedSampler(dataset, shuffle=True) if distributed else None
    loader = DataLoader(
        dataset,
        batch_size=int(cfg.batch_size),
        shuffle=sampler is None,
        sampler=sampler,
        generator=data_generator,
        num_workers=int(cfg.num_workers),
        collate_fn=collate_windows,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=int(cfg.num_workers) > 0,
        prefetch_factor=int(cfg.get("prefetch_factor", 4)) if int(cfg.num_workers) > 0 else None,
    )
    optimizer = _optimizer(model, cfg)
    ema = ModelEMA(model, decay=float(cfg.recipe.ema_decay))
    text_encoder = None
    raw_model = model
    step = _resume(cfg, raw_model, ema, optimizer, device)
    _apply_optimizer_overrides(optimizer, cfg)
    if distributed:
        model = DistributedDataParallel(model, device_ids=[local_rank] if device.type == "cuda" else None, find_unused_parameters=not bool(cfg.recipe.predict_future))
    micro = int(cfg.batch_size)
    global_batch = int(cfg.data.global_batch_size)
    if global_batch % (micro * world) != 0:
        raise ValueError(
            f"global batch {global_batch} is not divisible by batch_size {micro} * world {world}"
        )
    grad_accum = global_batch // (micro * world)
    steps = int(cfg.max_steps)
    schedule_steps = int(cfg.get("schedule_steps") or steps)
    skip_future_loss = float(cfg.get("skip_future_loss", 3.0) or 0.0)
    skip_action_loss = float(cfg.get("skip_action_loss", 0.5) or 0.0)
    max_skip_streak = int(cfg.get("max_skip_streak", 3))
    finite_check_every = int(cfg.get("finite_check_every", 100))
    log_grad_threshold = float(cfg.get("log_grad_threshold", 0.5) or 0.0)
    skip_grad_norm = float(cfg.get("skip_grad_norm", 1.0) or 0.0)
    if skip_grad_norm <= 0.0:
        raise ValueError("skip_grad_norm must be positive; refusing to disable gradient skipping")
    max_grad_large_streak = int(cfg.get("max_grad_large_streak", 2))
    future_stop_mean = float(cfg.get("future_stop_mean", 1.15) or 0.0)
    future_stop_window = int(cfg.get("future_stop_window", 500))
    future_stop_arm_after = int(cfg.get("future_stop_arm_after", 0) or 0)
    world_monitor_every = int(cfg.get("world_monitor_every", 50))
    world_fut_norm_warn = float(cfg.get("world_fut_norm_warn", 400.0) or 0.0)
    world_mod_warn = float(cfg.get("world_mod_warn", 6.0) or 0.0)
    world_stop_fut_norm = float(cfg.get("world_stop_fut_norm", 0.0) or 0.0)
    save_every = int(cfg.save_every)
    log_every = int(cfg.log_every)
    next_save = ((step // save_every) + 1) * save_every
    pending = 0
    skip_window = False
    micro_losses: list[tuple[float | None, float, float]] = []
    micro_meta: list[tuple[list[str], list[int]]] = []
    skipped_total = 0
    skip_streak = 0
    grad_large_streak = 0
    stop_training = False
    future_window: deque[float] = deque(maxlen=max(1, future_stop_window))
    future_stop_armed = False
    world_diag: tuple[float, float, float, float, float, float, float] | None = None
    optimizer.zero_grad(set_to_none=True)
    while step < steps and not stop_training:
        if sampler is not None:
            sampler.set_epoch(step)
        for batch in loader:
            batch = _batch_to_device(batch, device)
            if "text_embeds" not in batch:
                if text_encoder is None:
                    text_encoder = _frozen_text_encoder(cfg, device)
                encode_instructions(batch, text_encoder)
            batch = apply_condition_dropout(
                batch,
                camera_prob=float(cfg.recipe.camera_dropout),
                text_prob=float(cfg.recipe.text_dropout),
                proprio_prob=float(cfg.recipe.proprio_dropout),
                eligible_cameras=list(cfg.data.eligible_cameras),
            )
            monitor = None
            if world_monitor_every > 0 and pending == 0 and step % world_monitor_every == 0:
                monitor = _WorldMonitor(raw_model)
                monitor.__enter__()
            try:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and str(cfg.mixed_precision) == "bf16"):
                    out = model(batch)
                    raw_loss = out["loss"]
            finally:
                if monitor is not None:
                    monitor.__exit__(None, None, None)
                    world_diag = (
                        monitor.fut_norm,
                        monitor.fut_mod,
                        monitor.obs_mod,
                        monitor.t_emb_max,
                        monitor.t_emb_mean,
                        monitor.clip_obs,
                        monitor.clip_fut,
                    )
            loss_value = float(raw_loss) if bool(torch.isfinite(raw_loss).all()) else None
            action_value = float(out["action_loss"])
            future_value = float(out["future_loss"])
            micro_losses.append((loss_value, action_value, future_value))
            micro_meta.append((list(batch.get("episode_id", [])), list(batch.get("t", []))))
            loss_spike = (
                loss_value is not None
                and (
                    (skip_future_loss > 0.0 and future_value > skip_future_loss)
                    or (skip_action_loss > 0.0 and action_value > skip_action_loss)
                )
            )
            local_skip = loss_value is None or loss_spike
            if distributed:
                skip_tensor = torch.tensor(1.0 if local_skip else 0.0, device=device)
                dist.all_reduce(skip_tensor, op=dist.ReduceOp.MAX)
                local_skip = bool(float(skip_tensor) > 0.0)
            if local_skip:
                skip_window = True
            else:
                (raw_loss / grad_accum).backward()
            pending += 1
            if pending < grad_accum:
                continue

            _set_lrs(optimizer, step, schedule_steps)
            grad_norm = None
            group_norms = None
            skip_reason = None
            if skip_window:
                skip_reason = "nonfinite" if any(item[0] is None for item in micro_losses) else "loss_spike"
                optimizer.zero_grad(set_to_none=True)
            else:
                group_norms = _grad_norms(raw_model)
                grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                    raw_model.parameters(), float(cfg.max_grad_norm)
                )
                grad_norm = float(grad_norm_tensor)
                if not bool(torch.isfinite(grad_norm_tensor).all()):
                    skip_reason = "grad_nonfinite"
                elif skip_grad_norm > 0.0 and grad_norm > skip_grad_norm:
                    skip_reason = "grad_large"

            step_success = skip_reason is None
            if step_success:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(raw_model)
                if finite_check_every > 0 and step % finite_check_every == 0:
                    if not _parameters_finite(raw_model):
                        raise RuntimeError(f"non-finite parameters at step {step}")
                skip_streak = 0
                grad_large_streak = 0
            else:
                optimizer.zero_grad(set_to_none=True)
                skipped_total += 1
                fatal_skip = skip_reason in ("nonfinite", "grad_nonfinite", "grad_large")
                if fatal_skip:
                    skip_streak += 1
                else:
                    skip_streak = 0
                if skip_reason == "grad_large":
                    grad_large_streak += 1
                else:
                    grad_large_streak = 0
                if rank == 0:
                    print(
                        f"step {step} SKIP {skip_reason} "
                        f"loss {_mean([item[0] for item in micro_losses]):.4f} "
                        f"action {_mean([item[1] for item in micro_losses]):.4f} "
                        f"future {_mean([item[2] for item in micro_losses]):.4f} "
                        f"grad {_format_optional(grad_norm)} {_format_group_norms(group_norms)}",
                        flush=True,
                    )
                    print(f"step {step} BATCH {_format_batch_ids(micro_meta)}", flush=True)
                if fatal_skip and skip_streak >= max_skip_streak:
                    if rank == 0:
                        print(
                            f"stopping: skipped_total={skipped_total} skip_streak={skip_streak} "
                            f"at step {step}",
                            flush=True,
                        )
                    stop_training = True
                elif (
                    skip_reason == "grad_large"
                    and max_grad_large_streak > 0
                    and grad_large_streak >= max_grad_large_streak
                ):
                    if rank == 0:
                        print(
                            f"stopping: grad_large_streak={grad_large_streak} "
                            f"skipped_total={skipped_total} at step {step}",
                            flush=True,
                        )
                    stop_training = True

            future_mean = _mean([item[2] for item in micro_losses])
            if math.isfinite(future_mean):
                future_window.append(future_mean)
            if future_stop_mean > 0.0 and len(future_window) >= future_stop_window:
                window_mean = sum(future_window) / len(future_window)
                if not future_stop_armed and (
                    window_mean <= future_stop_mean
                    or (future_stop_arm_after > 0 and step >= future_stop_arm_after)
                ):
                    future_stop_armed = True
                    if rank == 0:
                        print(
                            f"arming: future mean {window_mean:.4f} over {len(future_window)} steps "
                            f"at step {step}; will stop above {future_stop_mean:.4f}",
                            flush=True,
                        )
                elif future_stop_armed and window_mean > future_stop_mean:
                    if rank == 0:
                        print(
                            f"stopping: future mean {window_mean:.4f} "
                            f"over {len(future_window)} steps exceeds {future_stop_mean:.4f} at step {step}",
                            flush=True,
                        )
                    stop_training = True

            if world_diag is not None:
                fut_norm, fut_mod, obs_mod, t_emb_max, t_emb_mean, clip_obs, clip_fut = world_diag
                if rank == 0:
                    print(
                        f"step {step} WORLD fut_norm {fut_norm:.2f} fut_mod {fut_mod:.4f} "
                        f"obs_mod {obs_mod:.4f} t_emb max {t_emb_max:.3f} mean {t_emb_mean:.3f} "
                        f"clip obs {clip_obs:.5f} fut {clip_fut:.5f}",
                        flush=True,
                    )
                    over_norm = world_fut_norm_warn > 0.0 and fut_norm > world_fut_norm_warn
                    over_mod = world_mod_warn > 0.0 and fut_mod > world_mod_warn
                    if over_norm or over_mod:
                        print(
                            f"step {step} WORLD_WARN fut_norm {fut_norm:.2f} "
                            f"(limit {world_fut_norm_warn:.2f}) fut_mod {fut_mod:.4f} "
                            f"(limit {world_mod_warn:.4f}): the future residual stream is "
                            f"growing without the future loss showing it",
                            flush=True,
                        )
                if world_stop_fut_norm > 0.0 and fut_norm > world_stop_fut_norm:
                    if rank == 0:
                        print(
                            f"stopping: future residual norm {fut_norm:.2f} exceeds "
                            f"{world_stop_fut_norm:.2f} at step {step}",
                            flush=True,
                        )
                    stop_training = True
                world_diag = None

            if rank == 0 and step % log_every == 0:
                print(
                    f"step {step} loss {_mean([item[0] for item in micro_losses]):.4f} "
                    f"action {_mean([item[1] for item in micro_losses]):.4f} "
                    f"future {_mean([item[2] for item in micro_losses]):.4f} "
                    f"grad {_format_optional(grad_norm)} skip {int(not step_success)} "
                    f"{_format_group_norms(group_norms)}",
                    flush=True,
                )
            if (
                rank == 0
                and step_success
                and log_grad_threshold > 0.0
                and grad_norm is not None
                and grad_norm > log_grad_threshold
            ):
                print(
                    f"step {step} GRAD_WARN grad {grad_norm:.4f} {_format_group_norms(group_norms)}",
                    flush=True,
                )
                print(f"step {step} BATCH {_format_batch_ids(micro_meta)}", flush=True)

            if rank == 0 and step_success and step >= next_save:
                _save(output / f"step_{step:07d}.pt", raw_model, ema, optimizer, step, stats, cfg)
                next_save += save_every

            pending = 0
            skip_window = False
            micro_losses = []
            micro_meta = []
            step += 1
            if step >= steps or stop_training:
                break
    if rank == 0 and _parameters_finite(raw_model):
        name = "final_stopped.pt" if stop_training else "final.pt"
        _save(output / name, raw_model, ema, optimizer, step, stats, cfg)
        if stop_training:
            print(f"saved {name} at step {step}; use the last stable checkpoint for resume", flush=True)
    elif rank == 0:
        print("not saving final.pt: non-finite parameters", flush=True)
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


def _resume(cfg, model, ema, optimizer, device) -> int:
    path = cfg.get("resume")
    if not path:
        return 0
    payload = torch.load(Path(str(path)), map_location="cpu", weights_only=False)
    # A pre-decoupling checkpoint has no obs_mod. Its observation modulation was
    # ada.proj(world.time(0)), which is constant and reproduced exactly here.
    # Leaving obs_mod at zero would zero the observation gates and deadlock them.
    state = dict(payload["model"])
    derived = migrate_obs_modulation(state, model)
    if derived:
        print(
            f"resume: derived {len(derived)} obs_mod tensors from ada.proj(time(0))",
            flush=True,
        )
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected checkpoint keys: {unexpected[:5]}")
    if missing:
        print(
            f"resume: initialized {len(missing)} new parameters, e.g. {missing[:3]}",
            flush=True,
        )
    if payload.get("ema"):
        ema_state = dict(payload["ema"])
        migrate_obs_modulation(ema_state, model)
        ema.load_state_dict(ema_state)
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and name not in ema.shadow:
                ema.shadow[name] = parameter.detach().float().clone()
        for key, value in ema.shadow.items():
            ema.shadow[key] = value.to(device)
    if bool(cfg.get("load_optimizer", True)) and payload.get("optimizer"):
        saved_names = payload.get("optimizer_param_names")
        if saved_names is None and derived:
            # AdamW keys its state by flat parameter index, so a checkpoint written
            # before obs_mod existed cannot be mapped onto the new order.
            print(
                "resume: checkpoint predates obs_mod and stores no parameter names; "
                "its optimizer state cannot be mapped. Starting with a fresh optimizer.",
                flush=True,
            )
        elif saved_names is None:
            optimizer.load_state_dict(payload["optimizer"])
        else:
            current_names = _optimizer_param_names(optimizer)
            optimizer.load_state_dict(
                remap_optimizer_state(payload["optimizer"], saved_names, current_names)
            )
    for state_entry in optimizer.state.values():
        for key, value in state_entry.items():
            if torch.is_tensor(value):
                state_entry[key] = value.to(device)
    done = int(payload["step"])
    print(f"resumed {path} at step {done}", flush=True)
    return done + 1


def _optimizer_param_names(optimizer: torch.optim.Optimizer) -> list[str]:
    """Flat parameter order the optimizer's state dict is keyed by."""
    return list(getattr(optimizer, "param_names", []))


def build_model(cfg) -> LaJEPA:
    factors = [int(v) for v in cfg.data.reduction_factors]
    reduction = "identity" if bool(cfg.data.reduction_in_store) else str(cfg.data.reduction)
    obs_encoder = None
    if bool(cfg.recipe.online_obs_encoder):
        variant = str(cfg.model.get("encoder_variant", "vit_l"))
        backbone = VJEPAEncoder_from_variant(variant, cfg)
        checkpoint = cfg.model.get("encoder_checkpoint")
        if variant == "vit_l" and not checkpoint:
            raise FileNotFoundError(
                "model.encoder_checkpoint must point at the frozen V-JEPA 2.1 ViT-L weights"
            )
        if checkpoint:
            backbone.load_checkpoint(checkpoint)
        by_size = cfg.data.get("lora_blocks_by_size")
        if by_size is not None and cfg.model.name in by_size:
            lora_blocks = int(by_size[cfg.model.name])
        else:
            lora_blocks = int(cfg.recipe.lora_blocks)
        obs_encoder = ObservationEncoder(
            backbone,
            lora_last_n=lora_blocks if bool(cfg.recipe.lora.enabled) else 0,
            lora_rank=int(cfg.recipe.lora.rank),
            lora_alpha=int(cfg.recipe.lora.alpha),
            lora_dropout=float(cfg.recipe.lora.dropout),
        )
    return LaJEPA(
        hidden_dim=int(cfg.model.hidden_dim),
        depth=int(cfg.model.depth),
        num_heads=int(cfg.model.num_heads),
        mlp_ratio=float(cfg.model.mlp_ratio),
        feature_dim=int(cfg.model.feature_dim),
        text_dim=int(cfg.model.text_dim),
        action_dim=int(cfg.data.action_dim),
        proprio_dim=int(cfg.data.proprio_dim),
        horizon=int(cfg.model.horizon),
        num_cameras=len(list(cfg.data.cameras)),
        reduction=reduction,
        factors=factors,
        predict_future=bool(cfg.recipe.predict_future),
        future_loss_weight=float(cfg.recipe.get("future_loss_weight", 1.0)),
        action_loss_weight=float(cfg.recipe.get("action_loss_weight", 1.0)),
        future_loss_clamp=_optional_float(cfg.recipe.get("future_loss_clamp")),
        action_loss_clamp=_optional_float(cfg.recipe.get("action_loss_clamp")),
        world_qk_norm=bool(cfg.recipe.get("world_qk_norm", False)),
        world_qk_scale=float(cfg.recipe.get("world_qk_scale", 1.0)),
        world_attn_scale=bool(cfg.recipe.get("world_attn_scale", False)),
        world_residual_norm=bool(cfg.recipe.get("world_residual_norm", False)),
        world_residual_gate_init=float(cfg.recipe.get("world_residual_gate_init", 0.0)),
        world_modulation_bound=_optional_float(cfg.recipe.get("world_modulation_bound", 8.0)),
        world_stream_norm_cap=_optional_float(cfg.recipe.get("world_stream_norm_cap")),
        world_head_norm=bool(cfg.recipe.get("world_head_norm", True)),
        world_time_norm_bound=_optional_float(cfg.recipe.get("world_time_norm_bound")),
        world_only=bool(cfg.recipe.get("world_only", False)),
        gradient_checkpointing=bool(cfg.model.gradient_checkpointing),
        obs_encoder=obs_encoder,
    )


def _frozen_text_encoder(cfg, device: torch.device) -> FrozenT5:
    name = str(cfg.model.get("text_encoder", "google/flan-t5-large"))
    encoder = FrozenT5(name).to(device)
    expected = int(cfg.model.text_dim)
    if int(encoder.output_dim) != expected:
        raise ValueError(f"{name} width {encoder.output_dim} does not match model.text_dim {expected}")
    return encoder


def VJEPAEncoder_from_variant(variant: str, cfg):
    from lajepa.features.vjepa_encoder import VJEPAEncoder

    if variant == "vit_l":
        return VJEPAEncoder.vit_l(rope_grid=int(cfg.model.get("rope_grid", 16)))
    if variant == "tiny":
        return VJEPAEncoder.tiny()
    raise ValueError(f"unknown encoder variant {variant}")


def _optimizer(model: LaJEPA, cfg) -> torch.optim.AdamW:
    decay, nodecay, lora = [], [], []
    decay_names, nodecay_names, lora_names = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "lora_" in name:
            lora.append(param)
            lora_names.append(name)
        elif param.ndim >= 2:
            decay.append(param)
            decay_names.append(name)
        else:
            nodecay.append(param)
            nodecay_names.append(name)
    groups = []
    names = []
    if decay:
        groups.append({"params": decay, "lr": float(cfg.learning_rate), "weight_decay": float(cfg.weight_decay), "kind": "policy"})
        names.extend(decay_names)
    if nodecay:
        groups.append({"params": nodecay, "lr": float(cfg.learning_rate), "weight_decay": 0.0, "kind": "policy"})
        names.extend(nodecay_names)
    if lora:
        groups.append({"params": lora, "lr": float(cfg.recipe.lora.lr), "weight_decay": 0.0, "kind": "lora"})
        names.extend(lora_names)
    optimizer = torch.optim.AdamW(
        groups,
        betas=(0.9, 0.95),
        eps=float(cfg.get("optimizer_eps", 1e-8)),
    )
    # AdamW keys its saved state by flat parameter index, so the names are kept
    # to remap a resume after a parameter is inserted.
    optimizer.param_names = names
    return optimizer


def _set_lrs(optimizer, step: int, total: int) -> None:
    for group in optimizer.param_groups:
        base = group["lr"] if "base_lr" not in group else group["base_lr"]
        group.setdefault("base_lr", group["lr"])
        scale = lora_lr_scale(step, total) if group["kind"] == "lora" else policy_lr_scale(step, total)
        group["lr"] = group["base_lr"] * scale


def _save(path, model, ema, optimizer, step, stats, cfg) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "optimizer_param_names": _optimizer_param_names(optimizer),
        "stats": stats,
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    # Write beside the target and rename it into place. A plain ``torch.save``
    # leaves a truncated file behind when the process is killed mid-save, and a
    # resume loop that always picks the newest checkpoint would then retry that
    # same broken file forever.
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


class _WorldMonitor:
    """Capture future-stream residual scale and AdaLN magnitude on demand.

    ``FinalHead`` normalizes its input, so the future loss is invariant to the
    residual scale and a runaway never shows up there. Measured on the failed
    joint run, the future residual norm went 70 -> 292669 and the AdaLN scale
    2.3 -> 105 while the logged future loss only moved 0.88 -> 1.34. Watching
    these two quantities makes the failure visible thousands of steps earlier.
    fut_mod is the raw AdaLN output, taken before modulation_bound, so it keeps
    reporting drift once the bound caps the effect. Hooks are installed only on
    monitored steps, so the cost is negligible.

    obs_mod is reported as well, for the opposite reason. Decoupling the
    observation stream from ada(t_obs) removed the future loss's free gradient
    on the observation modulation, so obs_mod now has to grow on its own. On a
    tiny proxy it was 18x smaller after 400 steps than under the shared ada
    (0.070 vs 1.27), so a from-scratch run should be watched for an observation
    stream that never becomes modulated. Resumed runs are unaffected: the
    migration reproduces the old ada(t_obs) value exactly.
    """

    def __init__(self, model):
        self.model = model
        self.handles: list = []
        self.fut_norm = 0.0
        self.fut_mod = 0.0
        self.obs_mod = 0.0
        self.t_emb_max = 0.0
        self.t_emb_mean = 0.0
        self.clip_obs = 0.0
        self.clip_fut = 0.0

    def __enter__(self):
        for block in self.model.world.blocks:
            self.handles.append(block.register_forward_hook(self._block_hook))
            self.handles.append(block.ada.register_forward_hook(self._ada_hook))
        self.handles.append(self.model.world.time.register_forward_hook(self._time_hook))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.handles = []
        self.obs_mod = max(
            (float(block.obs_mod.detach().float().abs().max()) for block in self.model.world.blocks),
            default=0.0,
        )
        return False

    def _block_hook(self, module, _inputs, output):
        h_obs, h_fut = output[0], output[1]
        if h_fut.shape[1]:
            self.fut_norm = max(self.fut_norm, float(h_fut.detach().float().norm(dim=-1).mean()))
        # A capped token lands exactly on the cap, so tokens at the cap are the
        # ones that were clipped. Reported because the observation stream feeds
        # the action pathway and must not be clipped unnoticed.
        cap = getattr(module, "stream_norm_cap", None)
        if cap is not None:
            if h_obs.shape[1]:
                self.clip_obs = max(
                    self.clip_obs,
                    float((h_obs.detach().float().norm(dim=-1) >= 0.999 * cap).float().mean()),
                )
            if h_fut.shape[1]:
                self.clip_fut = max(
                    self.clip_fut,
                    float((h_fut.detach().float().norm(dim=-1) >= 0.999 * cap).float().mean()),
                )

    def _ada_hook(self, _module, _inputs, output):
        for chunk in output:
            self.fut_mod = max(self.fut_mod, float(chunk.detach().float().abs().max()))

    def _time_hook(self, _module, _inputs, output):
        norms = output.detach().float().norm(dim=-1)
        self.t_emb_max = max(self.t_emb_max, float(norms.max()))
        self.t_emb_mean = float(norms.mean())


def _mean(values) -> float:
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return sum(finite) / len(finite) if finite else float("nan")


def _format_optional(value) -> str:
    if value is None or not math.isfinite(float(value)):
        return "nan"
    return f"{float(value):.4f}"


def _parameters_finite(model) -> bool:
    for parameter in model.parameters():
        if not bool(torch.isfinite(parameter).all()):
            return False
    return True


def _grad_norms(model) -> dict[str, float]:
    totals: dict[str, torch.Tensor] = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        key = name.split(".", 1)[0]
        total = parameter.grad.detach().float().square().sum()
        totals[key] = totals.get(key, 0.0) + total
    return {key: math.sqrt(float(value)) for key, value in totals.items()}


def _format_group_norms(norms: dict[str, float] | None) -> str:
    if not norms:
        return "groups -"
    return "groups " + " ".join(f"{key}={value:.4f}" for key, value in sorted(norms.items()))


def _format_batch_ids(meta: list[tuple[list[str], list[int]]]) -> str:
    parts = []
    for index, (episode_ids, times) in enumerate(meta):
        pairs = [
            f"{episode_ids[item]}@{times[item]}"
            for item in range(min(2, len(episode_ids), len(times)))
        ]
        parts.append(f"m{index}:" + ",".join(pairs))
    return " | ".join(parts)


def _optional_float(value):
    if value is None:
        return None
    value = float(value)
    return value if value > 0.0 else None


def _apply_optimizer_overrides(optimizer, cfg) -> None:
    eps = float(cfg.get("optimizer_eps", 1e-8))
    for group in optimizer.param_groups:
        kind = group.get("kind")
        if kind == "lora":
            group["base_lr"] = float(cfg.recipe.lora.lr)
        elif kind == "policy":
            group["base_lr"] = float(cfg.learning_rate)
        else:
            group.setdefault("base_lr", group["lr"])
        group["eps"] = eps


def _batch_to_device(batch: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return moved


def _init_distributed():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world <= 1:
        return False, 0, 1, 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    return True, dist.get_rank(), dist.get_world_size(), local_rank
