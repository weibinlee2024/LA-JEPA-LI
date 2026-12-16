"""Fit action/state percentiles and feature moments, then save them with the run.

The file written here is what training and evaluation reload. Do not recompute
these statistics on the evaluation split.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lajepa.data.dataset import load_episode_arrays
from lajepa.data.normalize import ChannelMoments, fit_percentile, save_stats, variance_scales
from lajepa.features.store import FeatureStore


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--feature-store", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gripper-indices", default="")
    parser.add_argument("--clamp", type=float, default=None)
    parser.add_argument("--variance-windows", type=int, default=64)
    parser.add_argument(
        "--feature-stride",
        type=int,
        default=1,
        help="sample one timestamp every N frames for feature moments",
    )
    args = parser.parse_args()
    if args.feature_stride < 1:
        raise ValueError("--feature-stride must be >= 1")
    manifest = json.loads(Path(args.manifest).read_text())
    root = Path(args.manifest).parent
    actions, states = [], []
    episodes = manifest["episodes"]
    for index, episode in enumerate(episodes, start=1):
        arrays = load_episode_arrays(root, episode)
        actions.append(np.asarray(arrays["actions"], dtype=np.float32))
        states.append(np.asarray(arrays["states"], dtype=np.float32))
        if index == 1 or index % 50 == 0 or index == len(episodes):
            print(f"actions {index}/{len(episodes)}", flush=True)
    gripper = [int(part) for part in args.gripper_indices.split(",") if part != ""]
    action_norm = fit_percentile(np.concatenate(actions, axis=0), gripper, args.clamp)
    state_norm = fit_percentile(np.concatenate(states, axis=0), gripper, args.clamp)
    store = FeatureStore.open(args.feature_store)
    dim = int(store.meta["feature_dim"])
    obs_moments, fut_moments = ChannelMoments(dim), ChannelMoments(dim)
    cameras = store.meta["cameras"]
    windows = {camera: [] for camera in cameras}
    wanted = {episode["id"] for episode in manifest["episodes"]}
    missing = sorted(wanted.difference(store.episode_ids()))
    if missing:
        raise KeyError(f"{len(missing)} manifest episodes are absent from the feature store, first {missing[0]}")
    feature_ids = [episode_id for episode_id in store.episode_ids() if episode_id in wanted]
    for index, episode_id in enumerate(feature_ids, start=1):
        length = store.length(episode_id)
        timesteps = range(0, length, args.feature_stride)
        for t in timesteps:
            for camera in cameras:
                obs_moments.update(store.read_obs(episode_id, camera, t))
                future = store.read_future(episode_id, camera, t)
                fut_moments.update(future)
                if len(windows[camera]) < args.variance_windows:
                    windows[camera].append(future)
        if index == 1 or index % 20 == 0 or index == len(feature_ids):
            print(
                f"features {index}/{len(feature_ids)} "
                f"(stride {args.feature_stride})",
                flush=True,
            )
    obs_mean, obs_std = obs_moments.mean_std()
    fut_mean, fut_std = fut_moments.mean_std()
    per_camera = []
    for camera in cameras:
        stacked = np.concatenate([(sample - fut_mean) / np.maximum(fut_std, 1e-6) for sample in windows[camera]], axis=0)
        per_camera.append(stacked)
    scales = variance_scales(per_camera)
    save_stats(
        args.output,
        {
            "action": action_norm.state_dict(),
            "state": state_norm.state_dict(),
            "features": {
                "obs_mean": obs_mean,
                "obs_std": obs_std,
                "fut_mean": fut_mean,
                "fut_std": fut_std,
                "fut_cam_scale": scales,
            },
        },
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
