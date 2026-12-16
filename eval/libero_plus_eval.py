"""LIBERO-Plus closed-loop evaluation for La-JEPA checkpoints.

The plus simulator is used as a drop-in replacement for LIBERO. Its benchmark
uses the original suite names but expanded task lists, so the base evaluator is
not reused directly. This runner keeps the official plus protocol: one trial
per task, the base instruction for non-language perturbations, and the
paraphrase for language perturbations.

Launch through ``scripts/eval_libero_plus.sh``: it puts the local ImageMagick
libraries on ``LD_LIBRARY_PATH`` before Python starts, which ``wand`` needs for
the sensor-noise perturbations.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import yaml

from eval.libero_eval import (
    FrameHistory,
    SETTLE_STEPS,
    SUITE_MAX_STEPS,
    _encode_text,
    libero_proprio,
    prepare_images,
)
from eval.libero_plus_instructions import (
    load_instruction_overrides,
    resolve_instruction,
    strip_perturbation_suffix,
)
from lajepa.inference import LaJEPAPolicy

PLUS_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def _default_plus_root() -> Path:
    configured = os.environ.get("LIBERO_PLUS_ROOT")
    if configured:
        return Path(configured)
    return _repo_root() / "data" / "libero_plus"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _configure_runtime(root: Path, config_dir: Path, magick_home: Path | None) -> None:
    config_dir.mkdir(parents=True, exist_ok=True)
    datasets = root / "libero" / "datasets"
    config = {
        "assets": str(root / "libero" / "libero" / "assets"),
        "bddl_files": str(root / "libero" / "libero" / "bddl_files"),
        "benchmark_root": str(root / "libero" / "libero"),
        "datasets": str(datasets if datasets.exists() else root / "libero"),
        "init_states": str(root / "libero" / "libero" / "init_files"),
    }
    (config_dir / "config.yaml").write_text(yaml.safe_dump(config))
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)

    if magick_home is not None and magick_home.exists():
        os.environ.setdefault("MAGICK_HOME", str(magick_home))
        os.environ.setdefault("MAGICK_CONFIGURE_PATH", str(magick_home / "etc" / "ImageMagick-6"))
        library_dir = magick_home / "lib" / "x86_64-linux-gnu"
        previous = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = str(library_dir) + (":" + previous if previous else "")

    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    if "libero" in sys.modules:
        raise RuntimeError("libero was imported before the LIBERO-Plus runtime was configured")

    original_load = torch.load

    def _load_with_legacy_default(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = _load_with_legacy_default


def _load_classification(root: Path) -> dict[str, dict[str, dict]]:
    path = root / "libero" / "libero" / "benchmark" / "task_classification.json"
    payload = json.loads(path.read_text())
    return {
        suite: {item["name"]: item for item in items}
        for suite, items in payload.items()
    }


def _load_records(path: Path) -> tuple[list[dict], set[tuple[str, int, int]]]:
    if not path.exists():
        return [], set()
    records = []
    completed = set()
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        records.append(record)
        if "error" not in record:
            completed.add(
                (str(record["suite"]), int(record["task_index"]), int(record["episode"]))
            )
    return records, completed


def _task_record(
    suite: str,
    task_index: int,
    task,
    item: dict,
    instruction: str,
    episode: int,
    success: bool,
    steps: int,
    max_steps: int,
) -> dict:
    return {
        "suite": suite,
        "task_index": task_index,
        "classification_id": item.get("id"),
        "task_name": task.name,
        "category": item.get("category"),
        "difficulty": item.get("difficulty_level"),
        "episode": episode,
        "success": bool(success),
        "steps": steps,
        "max_steps": max_steps,
        "instruction": instruction,
    }


def _error_record(
    suite: str,
    task_index: int,
    task,
    item: dict,
    instruction: str,
    episode: int,
    error: str,
) -> dict:
    record = _task_record(
        suite, task_index, task, item, instruction, episode, False, 0, 0
    )
    record.pop("success")
    record.pop("steps")
    record.pop("max_steps")
    record["error"] = error
    return record


def _bucket(bucket: dict, key, success: bool) -> None:
    item = bucket.setdefault(key, {"successes": 0, "episodes": 0})
    item["episodes"] += 1
    item["successes"] += int(success)


def _summarize(records: list[dict], args, checkpoint: Path) -> dict:
    by_suite: dict = {}
    by_category: dict = {}
    by_difficulty: dict = {}
    successes = 0
    episodes = 0
    errors = 0
    for record in records:
        if "error" in record:
            errors += 1
            continue
        success = bool(record["success"])
        successes += int(success)
        episodes += 1
        _bucket(by_suite, record["suite"], success)
        _bucket(by_category, record.get("category") or "unknown", success)
        _bucket(by_difficulty, record.get("difficulty"), success)

    def finish(bucket: dict) -> dict:
        result = {}
        for key, value in sorted(bucket.items(), key=lambda item: str(item[0])):
            total = value["episodes"]
            result[str(key)] = {
                "successes": value["successes"],
                "episodes": total,
                "success_rate": value["successes"] / max(total, 1),
            }
        return result

    return {
        "checkpoint": str(checkpoint),
        "use_ema": bool(args.use_ema),
        "episodes_per_task": int(args.episodes_per_task),
        "suites": list(args.suites),
        "overall": {
            "successes": successes,
            "episodes": episodes,
            "success_rate": successes / max(episodes, 1),
            "errors": errors,
        },
        "by_suite": finish(by_suite),
        "by_category": finish(by_category),
        "by_difficulty": finish(by_difficulty),
    }


def _print_summary(summary: dict) -> None:
    overall = summary["overall"]
    print(
        f"overall: {overall['successes']}/{overall['episodes']} "
        f"({overall['success_rate']:.2%}), errors {overall['errors']}",
        flush=True,
    )
    for suite, value in summary["by_suite"].items():
        print(
            f"{suite}: {value['successes']}/{value['episodes']} "
            f"({value['success_rate']:.2%})",
            flush=True,
        )
    for category, value in summary["by_category"].items():
        print(
            f"  {category}: {value['successes']}/{value['episodes']} "
            f"({value['success_rate']:.2%})",
            flush=True,
        )


def evaluate(args) -> dict:
    root = Path(args.libero_plus_root or os.environ.get("LIBERO_PLUS_ROOT", "") or _default_plus_root())
    if not (root / "libero" / "libero" / "benchmark" / "__init__.py").exists():
        raise FileNotFoundError(f"LIBERO-Plus repo not found at {root}")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    magick_home = Path(args.magick_home) if args.magick_home else _repo_root() / ".deps" / "imagemagick6" / "usr"
    _configure_runtime(root, output / "libero_plus_config", magick_home)

    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    records_path = output / "episodes.jsonl"
    if args.fresh and records_path.exists():
        records_path.unlink()
    records, completed = _load_records(records_path)
    classification = _load_classification(root)
    overrides = load_instruction_overrides(args.instruction_dir or _repo_root() / "assets" / "libero_plus_fixed_instructions")

    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(int(args.seed))
    policy = LaJEPAPolicy.from_checkpoint(
        args.checkpoint, device=args.device, use_ema=args.use_ema
    )
    suites = [suite.strip() for suite in args.suites if suite.strip()]
    for suite in suites:
        if suite not in PLUS_SUITES:
            raise ValueError(f"unknown LIBERO-Plus suite {suite!r}")
    benchmark_dict = benchmark.get_benchmark_dict()
    started = time.time()
    episodes_done = 0

    with records_path.open("a") as handle:
        for suite in suites:
            with contextlib.redirect_stdout(io.StringIO()):
                suite_instance = benchmark_dict[suite]()
            total_tasks = suite_instance.get_num_tasks()
            limit = min(total_tasks, int(args.max_tasks)) if args.max_tasks else total_tasks
            suite_successes = 0
            suite_episodes = 0
            for task_index in range(int(args.task_start), limit):
                pending = [
                    episode
                    for episode in range(int(args.episodes_per_task))
                    if (suite, task_index, episode) not in completed
                ]
                if not pending:
                    continue
                task = suite_instance.get_task(task_index)
                item = classification.get(suite, {}).get(task.name, {})
                category = item.get("category")
                instruction = resolve_instruction(
                    f"{suite}/{task_index}",
                    task.language,
                    category=category,
                    base_instruction=strip_perturbation_suffix(task.language),
                    overrides=overrides,
                )
                try:
                    text, text_mask = _encode_text(policy, instruction)
                    init_states = suite_instance.get_task_init_states(task_index)
                    bddl_file = suite_instance.get_task_bddl_file_path(task_index)
                except Exception as exc:
                    record = _error_record(
                        suite,
                        task_index,
                        task,
                        item,
                        instruction,
                        pending[0],
                        f"{type(exc).__name__}: {exc}",
                    )
                    handle.write(json.dumps(record) + "\n")
                    handle.flush()
                    records.append(record)
                    print(f"[{suite}] task {task_index} setup failed: {exc}", flush=True)
                    continue

                max_steps = SUITE_MAX_STEPS[suite]
                for episode in pending:
                    env = None
                    steps = 0
                    success = False
                    try:
                        env = OffScreenRenderEnv(
                            bddl_file_name=bddl_file,
                            camera_heights=256,
                            camera_widths=256,
                        )
                        env.reset()
                        obs = env.set_init_state(init_states[episode])
                        for _ in range(SETTLE_STEPS):
                            obs, _, _, _ = env.step(
                                np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
                            )
                        history = FrameHistory()
                        policy.reset()
                        for steps in range(1, max_steps + 1):
                            frame = prepare_images(obs)
                            clip = history.update(frame)
                            action = policy.act(
                                clip, libero_proprio(obs), text, text_mask
                            )
                            obs, _, done, _ = env.step(action.astype(np.float32))
                            if done:
                                success = True
                                break
                        record = _task_record(
                            suite,
                            task_index,
                            task,
                            item,
                            instruction,
                            episode,
                            success,
                            steps,
                            max_steps,
                        )
                    except Exception as exc:
                        record = _error_record(
                            suite,
                            task_index,
                            task,
                            item,
                            instruction,
                            episode,
                            f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}",
                        )
                    finally:
                        if env is not None:
                            env.close()

                    handle.write(json.dumps(record) + "\n")
                    handle.flush()
                    records.append(record)
                    if "error" in record:
                        print(
                            f"[{suite}] task {task_index} episode {episode} error: "
                            f"{record['error'].splitlines()[0]}",
                            flush=True,
                        )
                        continue
                    suite_episodes += 1
                    suite_successes += int(success)
                    episodes_done += 1
                    if (
                        args.verbose
                        or episodes_done % int(args.progress_every) == 0
                        or success
                    ):
                        elapsed = (time.time() - started) / 60.0
                        rate = episodes_done / max(time.time() - started, 1e-6)
                        print(
                            f"[{suite}] task {task_index + 1}/{limit} ep {episode} "
                            f"success={int(success)} steps={steps} | "
                            f"suite {suite_successes}/{suite_episodes} | "
                            f"total {episodes_done} | {elapsed:.1f} min | "
                            f"{rate:.2f} ep/s",
                            flush=True,
                        )
                        (output / "progress.json").write_text(
                            json.dumps(
                                {
                                    "suite": suite,
                                    "task_index": task_index + 1,
                                    "task_limit": limit,
                                    "suite_successes": suite_successes,
                                    "suite_episodes": suite_episodes,
                                    "total_episodes": episodes_done,
                                    "elapsed_min": elapsed,
                                    "episodes_per_second": rate,
                                },
                                indent=2,
                            )
                            + "\n"
                        )
            print(
                f"[{suite}] finished: {suite_successes}/{suite_episodes}",
                flush=True,
            )
            summary = _summarize(records, args, Path(args.checkpoint))
            (output / f"summary_{suite}.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
            )

    summary = _summarize(records, args, Path(args.checkpoint))
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    _print_summary(summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a La-JEPA checkpoint on LIBERO-Plus")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--libero-plus-root", default=None)
    parser.add_argument("--suites", nargs="+", default=list(PLUS_SUITES))
    parser.add_argument("--episodes-per-task", type=int, default=1)
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument("--task-start", type=int, default=0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--use-ema", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--instruction-dir", default=None)
    parser.add_argument("--magick-home", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
