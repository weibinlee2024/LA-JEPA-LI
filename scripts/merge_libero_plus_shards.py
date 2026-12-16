"""Merge LIBERO-Plus shard JSONL files and print aggregate success rates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _summarize(records: list[dict]) -> dict:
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
        for bucket, key in (
            (by_suite, record["suite"]),
            (by_category, record.get("category") or "unknown"),
            (by_difficulty, record.get("difficulty")),
        ):
            item = bucket.setdefault(key, {"successes": 0, "episodes": 0})
            item["episodes"] += 1
            item["successes"] += int(success)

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="shard output directories")
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--use-ema", action="store_true")
    args = parser.parse_args()

    records: dict[tuple[str, int, int], dict] = {}
    for directory in args.inputs:
        path = Path(directory) / "episodes.jsonl"
        if not path.exists():
            print(f"skip missing {path}")
            continue
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            key = (str(record["suite"]), int(record["task_index"]), int(record["episode"]))
            previous = records.get(key)
            if previous is None or ("error" in previous and "error" not in record):
                records[key] = record

    ordered = [records[key] for key in sorted(records)]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "episodes_merged.jsonl").open("w") as handle:
        for record in ordered:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = _summarize(ordered)
    summary["checkpoint"] = args.checkpoint
    summary["use_ema"] = bool(args.use_ema)
    summary["shards"] = [str(Path(item).resolve()) for item in args.inputs]
    (output / "summary_merged.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )

    overall = summary["overall"]
    print(
        f"overall: {overall['successes']}/{overall['episodes']} "
        f"({overall['success_rate']:.2%}), errors {overall['errors']}"
    )
    for suite, value in summary["by_suite"].items():
        print(
            f"{suite}: {value['successes']}/{value['episodes']} "
            f"({value['success_rate']:.2%})"
        )
    for category, value in summary["by_category"].items():
        print(
            f"  {category}: {value['successes']}/{value['episodes']} "
            f"({value['success_rate']:.2%})"
        )


if __name__ == "__main__":
    main()
