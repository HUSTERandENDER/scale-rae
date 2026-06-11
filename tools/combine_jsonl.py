#!/usr/bin/env python
import argparse
import json
import os
import random
from typing import List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Combine JSONL files with optional deterministic shuffle.")
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lines: List[str] = []
    input_counts = {}
    for path in args.input:
        count = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                json.loads(line)
                lines.append(line)
                count += 1
        input_counts[path] = count

    if args.shuffle:
        rng = random.Random(args.seed)
        rng.shuffle(lines)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")

    print(json.dumps({"output": args.output, "total": len(lines), "input_counts": input_counts}, indent=2))


if __name__ == "__main__":
    main()
