"""Recompute action/state stats for a filtered manifest, reusing feature moments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lajepa.data.dataset import load_episode_arrays
from lajepa.data.normalize import fit_percentile, save_stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--source-stats", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gripper-indices", default="")
    parser.add_argument("--clamp", type=float, default=None)
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text())
    root = manifest_path.parent
    actions, states = [], []
    episodes = manifest["episodes"]
    for index, episode in enumerate(episodes, start=1):
        arrays = load_episode_arrays(root, episode)
        actions.append(np.asarray(arrays["actions"], dtype=np.float32))
        states.append(np.asarray(arrays["states"], dtype=np.float32))
        if index == 1 or index % 100 == 0 or index == len(episodes):
            print(f"params {index}/{len(episodes)}", flush=True)

    gripper = [int(part) for part in args.gripper_indices.split(",") if part]
    action_norm = fit_percentile(np.concatenate(actions, axis=0), gripper, args.clamp)
    state_norm = fit_percentile(np.concatenate(states, axis=0), gripper, args.clamp)
    source = torch.load(args.source_stats, map_location="cpu", weights_only=False)
    payload = {
        "action": action_norm.state_dict(),
        "state": state_norm.state_dict(),
        "features": source["features"],
    }
    save_stats(args.output, payload)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
