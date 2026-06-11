#!/usr/bin/env python
import argparse
import json
import os
import random
from collections import Counter
from typing import Any, Dict, Iterable, List, Tuple


def image_prefix(image_path: str) -> str:
    return image_path.replace("\\", "/").split("/", 1)[0]


def load_archive_paths(plan_path: str) -> List[str]:
    with open(plan_path, "r", encoding="utf-8") as f:
        plan = json.load(f)
    return [
        item["path"]
        for item in plan.get("sources", {}).get("cambrian7m", {}).get("image_archives", [])
        if "path" in item
    ]


def candidate_archives(prefix: str, archive_paths: Iterable[str]) -> List[str]:
    exact = f"{prefix}.tar.gz"
    parts = f"{prefix}.tar.gz_part"
    matches = [path for path in archive_paths if path == exact or path.startswith(parts)]
    return sorted(matches)


def reservoir_sample_jsonl(path: str, target: int, seed: int) -> Tuple[List[Dict[str, Any]], int]:
    rng = random.Random(seed)
    sample: List[Dict[str, Any]] = []
    seen = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            seen += 1
            record = json.loads(line)
            if len(sample) < target:
                sample.append(record)
            else:
                index = rng.randrange(seen)
                if index < target:
                    sample[index] = record
    return sample, seen


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reservoir-sample Cambrian7M JSONL and report needed image archives.")
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--target", type=int, default=19_802)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    archive_paths = load_archive_paths(args.plan)
    sample, total_seen = reservoir_sample_jsonl(args.input_jsonl, args.target, args.seed)

    prefix_counts: Counter[str] = Counter()
    missing_image = 0
    for record in sample:
        image = record.get("image")
        if isinstance(image, list):
            image = image[0] if image else None
        if not image:
            missing_image += 1
            continue
        prefix_counts[image_prefix(str(image))] += 1
        record.setdefault("metadata", {})
        if isinstance(record["metadata"], dict):
            record["metadata"]["source"] = "cambrian7m"

    required_archives: Dict[str, List[str]] = {}
    unresolved_prefixes: List[str] = []
    for prefix in sorted(prefix_counts):
        matches = candidate_archives(prefix, archive_paths)
        if matches:
            required_archives[prefix] = matches
        else:
            unresolved_prefixes.append(prefix)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_jsonl)), exist_ok=True)
    with open(args.output_jsonl, "w", encoding="utf-8") as f:
        for record in sample:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    report = {
        "input_jsonl": os.path.abspath(args.input_jsonl),
        "output_jsonl": os.path.abspath(args.output_jsonl),
        "seed": args.seed,
        "target": args.target,
        "total_seen": total_seen,
        "sampled": len(sample),
        "missing_image_records": missing_image,
        "image_prefix_counts": dict(sorted(prefix_counts.items())),
        "required_archives": required_archives,
        "unresolved_prefixes": unresolved_prefixes,
        "warning": (
            "If sampled records hit split archives such as allava.tar.gz_part* or "
            "data_engine.tar.gz_part*, all matching parts are needed before extraction."
        ),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: report[k] for k in ("sampled", "total_seen", "missing_image_records")}, indent=2))
    print(f"Wrote {args.output_jsonl}")
    print(f"Wrote {args.report}")


if __name__ == "__main__":
    main()
