"""Fixed-batch probe for comparing checkpoints without closed-loop rollouts.

The same dataset indices, tau, and noise seed are used for every checkpoint, so
future/action losses and hidden-state statistics are directly comparable.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lajepa.models.lajepa as lajepa_module
from lajepa.checkpoint import load_state_with_migration
from lajepa.data.dataset import EpisodeWindowDataset, collate_windows
from lajepa.data.normalize import PercentileNormalizer
from lajepa.models.encoders import FrozenT5, encode_instructions
from lajepa.train import build_model


def _hidden_stats(value: torch.Tensor | None) -> dict | None:
    if value is None or value.numel() == 0:
        return None
    hidden = value.detach().float().reshape(-1, value.shape[-1])
    if hidden.shape[0] > 4096:
        hidden = hidden[:4096]
    centered = hidden - hidden.mean(dim=0, keepdim=True)
    covariance = centered.T @ centered / max(int(centered.shape[0]), 1)
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
    total = eigenvalues.sum()
    if float(total) <= 0.0:
        effective_rank = 0.0
    else:
        probability = eigenvalues / total
        effective_rank = float(torch.exp(-(probability * torch.log(probability.clamp_min(1e-12))).sum()))
    return {
        "variance": float(centered.var(dim=0).mean()),
        "effective_rank": effective_rank,
        "token_norm": float(value.detach().float().norm(dim=-1).mean()),
    }


def _load_stats(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def _make_dataset(args, stats: dict) -> EpisodeWindowDataset:
    return EpisodeWindowDataset(
        manifest=args.manifest,
        normalizer_action=PercentileNormalizer.from_state(stats["action"]),
        normalizer_state=PercentileNormalizer.from_state(stats["state"]),
        feature_store=args.feature_store,
        cameras=["agentview", "wrist"],
        image_size=256,
        horizon=32,
        temporal_encoding="tube_motion",
        augment=False,
        vertical_fov_deg=45.0,
        return_images=True,
        lazy_hdf5=True,
        validate_features=False,
    )


def _probe(checkpoint: Path, args, dataset, text_encoder) -> dict:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    step = int(payload["step"])
    cfg = OmegaConf.create(payload["config"])
    cfg.model.encoder_checkpoint = str(args.encoder_checkpoint)
    cfg.data.manifest = str(args.manifest)
    cfg.data.feature_store = str(args.feature_store)
    cfg.data.stats_path = str(args.stats)

    model = build_model(cfg).to(args.device)
    load_state_with_migration(model, payload["model"])
    model.eval()
    del payload
    gc.collect()
    torch.cuda.empty_cache()

    captured = {}

    def world_hook(_module, _inputs, output):
        if isinstance(output, tuple) and len(output) >= 2:
            captured["h_fut"] = output[1]

    def action_hook(_module, _inputs, output):
        captured["h_act"] = output

    handles = [
        model.world.blocks[-1].register_forward_hook(world_hook),
        model.action.blocks[-1].register_forward_hook(action_hook),
    ]

    original_sliced = lajepa_module._sliced_mse
    per_sample_future: list[torch.Tensor] = []

    def sliced_wrapper(preds, targets, slices, max_error=None):
        numerator = preds[0].new_zeros(preds[0].shape[0])
        denominator = preds[0].new_zeros(preds[0].shape[0])
        for pred, target, item in zip(preds, targets, slices):
            error = (pred - target).pow(2)
            weight = item.keep.to(dtype=error.dtype)
            numerator = numerator + (error * weight.unsqueeze(-1)).sum(dim=(1, 2))
            denominator = denominator + weight.sum(dim=1) * pred.shape[-1]
        per_sample_future.append((numerator / denominator.clamp_min(1e-12)).detach().float().cpu())
        return original_sliced(preds, targets, slices, max_error)

    lajepa_module._sliced_mse = sliced_wrapper

    generator = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(dataset), generator=generator)[: args.num_samples].tolist()
    losses, actions, futures = [], [], []
    hidden_fut, hidden_act = [], []

    try:
        for batch_index in range(0, len(order), args.batch_size):
            indices = order[batch_index : batch_index + args.batch_size]
            samples = [dataset[index] for index in indices]
            batch = collate_windows(samples)
            batch = {
                key: value.to(args.device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            encode_instructions(batch, text_encoder)
            tau = torch.full((len(indices),), float(args.tau), device=args.device)
            torch.manual_seed(args.seed + batch_index // args.batch_size)
            captured.clear()
            with torch.no_grad(), torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"
            ):
                out = model(batch, tau_f=tau, tau_a=tau)
            losses.append(float(out["loss"]))
            actions.append(float(out["action_loss"]))
            futures.append(float(out["future_loss"]))
            hidden_fut.append(_hidden_stats(captured.get("h_fut")))
            hidden_act.append(_hidden_stats(captured.get("h_act")))
    finally:
        lajepa_module._sliced_mse = original_sliced
        for handle in handles:
            handle.remove()

    per_sample = torch.cat(per_sample_future).numpy() if per_sample_future else np.zeros(0)
    result = {
        "checkpoint": str(checkpoint),
        "step": step,
        "num_samples": len(order),
        "tau": float(args.tau),
        "loss": float(np.mean(losses)),
        "action": float(np.mean(actions)),
        "future": float(np.mean(futures)),
        "future_per_sample_max": float(per_sample.max()) if per_sample.size else None,
        "future_per_sample_p95": float(np.percentile(per_sample, 95)) if per_sample.size else None,
        "future_per_sample_median": float(np.median(per_sample)) if per_sample.size else None,
        "h_fut": _average_stats(hidden_fut),
        "h_act": _average_stats(hidden_act),
    }

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _average_stats(values: list[dict | None]) -> dict | None:
    usable = [value for value in values if value is not None]
    if not usable:
        return None
    return {
        key: float(np.mean([value[key] for value in usable]))
        for key in usable[0]
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/libero_all/manifest_all_nvme.json")
    parser.add_argument("--feature-store", type=Path, default=ROOT / "data/libero_all/features")
    parser.add_argument("--stats", type=Path, default=ROOT / "data/libero_all/stats_all.pt")
    parser.add_argument(
        "--encoder-checkpoint",
        type=Path,
        default=ROOT / "checkpoints/vjepa2_1_vitl_dist_vitG_384.pt",
    )
    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    stats = _load_stats(args.stats)
    dataset = _make_dataset(args, stats)
    text_encoder = FrozenT5("google/flan-t5-large").to(args.device)
    results = []
    for checkpoint in args.checkpoint:
        print(f"[probe] {checkpoint}", flush=True)
        result = _probe(checkpoint, args, dataset, text_encoder)
        results.append(result)
        print(json.dumps(result, indent=2), flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2))
        print(f"[probe] wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
