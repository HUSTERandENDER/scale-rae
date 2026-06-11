#!/usr/bin/env python
import argparse
import json
import math
import os
import random
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple


def read_jsonl(path: str) -> Iterable[Tuple[str, int, Dict[str, Any]]]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            yield path, line_no, json.loads(line)


def nested_get(record: Dict[str, Any], key: str) -> Optional[Any]:
    cur: Any = record
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def source_from_path(path: str) -> str:
    parent = os.path.basename(os.path.dirname(os.path.abspath(path)))
    stem = os.path.splitext(os.path.basename(path))[0]
    return parent or stem


def infer_source(record: Dict[str, Any], path: str, source_key: Optional[str], source_from_file: bool) -> str:
    if source_key:
        value = nested_get(record, source_key)
        if value is not None:
            return str(value)

    for key in ("source", "dataset", "category", "task", "metadata.source"):
        value = nested_get(record, key)
        if value is not None:
            return str(value)

    if source_from_file:
        return source_from_path(path)

    return "__all__"


def largest_remainder_counts(group_sizes: Dict[str, int], target_total: int) -> Dict[str, int]:
    total = sum(group_sizes.values())
    if total == 0 or target_total <= 0:
        return {key: 0 for key in group_sizes}

    raw = {key: group_sizes[key] * target_total / total for key in group_sizes}
    counts = {key: min(group_sizes[key], int(math.floor(value))) for key, value in raw.items()}
    remaining = target_total - sum(counts.values())

    order = sorted(group_sizes, key=lambda key: (raw[key] - counts[key], group_sizes[key]), reverse=True)
    for key in order:
        if remaining <= 0:
            break
        if counts[key] < group_sizes[key]:
            counts[key] += 1
            remaining -= 1

    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stratified proportional JSONL subsampling.")
    parser.add_argument("--input", nargs="+", required=True, help="Input JSONL file(s).")
    parser.add_argument("--output", required=True, help="Output JSONL path.")
    parser.add_argument("--report", default=None, help="Optional report JSON path.")
    parser.add_argument("--source-key", default=None, help="Nested source key, e.g. metadata.source.")
    parser.add_argument("--source-from-file", action="store_true", help="Use input file path as source fallback.")
    parser.add_argument("--fraction", type=float, default=None, help="Sample fraction in (0, 1].")
    parser.add_argument("--total", type=int, default=None, help="Target total sample count.")
    parser.add_argument("--per-source", type=int, default=None, help="Cap each source to this many samples.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.fraction is None and args.total is None and args.per_source is None:
        raise SystemExit("Specify one of --fraction, --total, or --per-source.")
    if args.fraction is not None and not (0 < args.fraction <= 1):
        raise SystemExit("--fraction must be in (0, 1].")

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    input_counts: Dict[str, int] = defaultdict(int)
    for path in args.input:
        for src_path, _line_no, record in read_jsonl(path):
            source = infer_source(record, src_path, args.source_key, args.source_from_file)
            groups[source].append(record)
            input_counts[source] += 1

    total_input = sum(len(records) for records in groups.values())
    if total_input == 0:
        raise SystemExit("No records found.")

    if args.per_source is not None:
        target_counts = {key: min(len(records), args.per_source) for key, records in groups.items()}
    else:
        target_total = args.total
        if target_total is None:
            target_total = max(1, int(round(total_input * args.fraction)))
        target_total = min(target_total, total_input)
        target_counts = largest_remainder_counts({key: len(records) for key, records in groups.items()}, target_total)

    rng = random.Random(args.seed)
    sampled: List[Dict[str, Any]] = []
    output_counts: Dict[str, int] = {}
    for source, records in groups.items():
        records_copy = list(records)
        rng.shuffle(records_copy)
        count = target_counts.get(source, 0)
        selected = records_copy[:count]
        sampled.extend(selected)
        output_counts[source] = len(selected)

    rng.shuffle(sampled)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for record in sampled:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    report = {
        "seed": args.seed,
        "inputs": [os.path.abspath(path) for path in args.input],
        "output": os.path.abspath(args.output),
        "total_input": total_input,
        "total_output": len(sampled),
        "input_counts": dict(sorted(input_counts.items())),
        "output_counts": dict(sorted(output_counts.items())),
    }
    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
