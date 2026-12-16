"""Replay LIBERO demos and keep only successful episodes."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--camera-size", type=int, default=8)
    args = parser.parse_args()

    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    payload = json.loads(Path(args.manifest).read_text())
    episodes = payload["episodes"]
    by_path: dict[str, list[dict]] = defaultdict(list)
    for episode in episodes:
        by_path[episode["path"]].append(episode)

    kept: list[dict] = []
    report = {
        "source_manifest": str(Path(args.manifest).resolve()),
        "total": len(episodes),
        "kept": 0,
        "removed": 0,
        "by_suite": {},
        "failed_ids": [],
    }
    suite_stats = defaultdict(lambda: {"total": 0, "kept": 0})
    processed = 0
    for suite in SUITES:
        task_suite = benchmark.get_benchmark_dict()[suite]()
        name_to_id = {task_suite.get_task(i).name: i for i in range(task_suite.n_tasks)}
        suite_eps = [ep for ep in episodes if ep["suite"] == suite]
        suite_stats[suite]["total"] = len(suite_eps)
        for path_str, path_eps in by_path.items():
            path = Path(path_str)
            if path.parent.name != suite:
                continue
            stem = path.stem
            if stem.endswith("_demo"):
                stem = stem[: -len("_demo")]
            if stem not in name_to_id:
                raise KeyError(f"cannot map {path} to a {suite} task")
            task_id = name_to_id[stem]
            bddl = task_suite.get_task_bddl_file_path(task_id)
            env = OffScreenRenderEnv(
                bddl_file_name=bddl,
                camera_heights=args.camera_size,
                camera_widths=args.camera_size,
            )
            try:
                with h5py.File(path, "r") as handle:
                    for episode in path_eps:
                        group = handle["data"][episode["demo"]]
                        init = np.asarray(group["states"][0], dtype=np.float64)
                        actions = np.asarray(group["actions"], dtype=np.float32)
                        env.reset()
                        env.set_init_state(init)
                        success = False
                        for action in actions:
                            _, _, done, _ = env.step(action)
                            if done:
                                success = True
                                break
                        processed += 1
                        if success:
                            kept.append(episode)
                            suite_stats[suite]["kept"] += 1
                        else:
                            report["failed_ids"].append(episode["id"])
                        if processed % 50 == 0:
                            print(
                                f"processed {processed}/{len(episodes)} kept={len(kept)} "
                                f"failed={len(report['failed_ids'])}",
                                flush=True,
                            )
            finally:
                env.close()

    kept_ids = {episode["id"] for episode in kept}
    kept_set = [episode for episode in episodes if episode["id"] in kept_ids]
    payload["episodes"] = kept_set
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(payload))
    report["kept"] = len(kept_set)
    report["removed"] = len(episodes) - len(kept_set)
    report["by_suite"] = dict(suite_stats)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2))
    print(
        f"wrote {args.output}: kept={len(kept_set)} removed={len(episodes) - len(kept_set)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
