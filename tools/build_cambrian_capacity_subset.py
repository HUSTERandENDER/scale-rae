#!/usr/bin/env python
import argparse
import json
import os
import random
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple


CAMBRIAN7M_WEIGHTS = {
    "language": 21.00,
    "general": 34.52,
    "ocr": 27.22,
    "counting": 8.71,
    "math": 7.20,
    "code": 0.87,
    "science": 0.88,
}

PREFIX_CATEGORY = {
    "Q-Instruct-DB": "general",
    "dvqa": "ocr",
    "chartqa": "ocr",
    "screen_qa": "ocr",
    "ocr_vqa": "ocr",
    "clevr": "counting",
    "geo170k": "math",
    "mathvision": "math",
    "design2code": "code",
    "scienceqa": "science",
    "pathvqa": "science",
}


def largest_remainder(weights: Dict[str, float], total: int) -> Dict[str, int]:
    weight_sum = sum(weights.values())
    raw = {key: weights[key] * total / weight_sum for key in weights}
    counts = {key: int(value) for key, value in raw.items()}
    remaining = total - sum(counts.values())
    order = sorted(weights, key=lambda key: raw[key] - counts[key], reverse=True)
    for key in order[:remaining]:
        counts[key] += 1
    return counts


def reservoir_add(groups: Dict[str, List[Dict[str, Any]]], seen: Counter, key: str, record: Dict[str, Any], limit: int, rng: random.Random) -> None:
    seen[key] += 1
    bucket = groups[key]
    if len(bucket) < limit:
        bucket.append(record)
        return
    index = rng.randrange(seen[key])
    if index < limit:
        bucket[index] = record


def normalize_image(value: Any) -> Optional[str]:
    if isinstance(value, list):
        value = value[0] if value else None
    if not value:
        return None
    return str(value).replace("\\", "/")


def image_prefix(image: str) -> str:
    return image.split("/", 1)[0]


def load_cambrian_archives(plan_path: str, selected_prefixes: List[str]) -> List[Dict[str, Any]]:
    with open(plan_path, "r", encoding="utf-8") as f:
        plan = json.load(f)
    archives = plan.get("sources", {}).get("cambrian7m", {}).get("image_archives", [])
    selected = []
    for item in archives:
        path = item.get("path", "")
        for prefix in selected_prefixes:
            if path == f"{prefix}.tar.gz" or path.startswith(f"{prefix}.tar.gz_part"):
                selected.append(item)
                break
    return selected


def make_output_record(record: Dict[str, Any], category: str, output_image_prefix: str) -> Dict[str, Any]:
    out = dict(record)
    out.setdefault("metadata", {})
    if not isinstance(out["metadata"], dict):
        out["metadata"] = {}
    out["metadata"].update(
        {
            "source": "cambrian7m",
            "cambrian_category": category,
            "original_source": record.get("source"),
        }
    )
    image = normalize_image(record.get("image"))
    if image:
        out["metadata"]["original_image"] = image
        out["image"] = f"{output_image_prefix}/{image}"
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a capacity-limited Cambrian-7M subset.")
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--mixed-output-jsonl", required=True)
    parser.add_argument("--image-output-jsonl", required=True)
    parser.add_argument("--archive-plan-output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--target-total", type=int, default=19_802)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-image-prefix", default="cambrian7m_capacity")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    quotas = largest_remainder(CAMBRIAN7M_WEIGHTS, args.target_total)
    selected_prefixes = sorted(PREFIX_CATEGORY)
    archives = load_cambrian_archives(args.plan, selected_prefixes)
    archive_prefixes = {
        path.split(".tar.gz", 1)[0].split(".tar.gz_part", 1)[0]
        for path in [item.get("path", "") for item in archives]
    }

    rng = random.Random(args.seed)
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen: Counter[str] = Counter()
    available: Counter[str] = Counter()
    skipped_prefixes: Counter[str] = Counter()

    with open(args.input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            image = normalize_image(record.get("image"))
            if not image:
                category = "language"
            else:
                prefix = image_prefix(image)
                category = PREFIX_CATEGORY.get(prefix)
                if category is None:
                    skipped_prefixes[prefix] += 1
                    continue
                if prefix not in archive_prefixes:
                    skipped_prefixes[prefix] += 1
                    continue

            available[category] += 1
            limit = quotas.get(category, 0)
            if limit <= 0:
                continue
            output_record = make_output_record(record, category, args.output_image_prefix)
            reservoir_add(groups, seen, category, output_record, limit, rng)

    mixed_records: List[Dict[str, Any]] = []
    for category in CAMBRIAN7M_WEIGHTS:
        mixed_records.extend(groups.get(category, []))
    rng.shuffle(mixed_records)
    image_records = [record for record in mixed_records if normalize_image(record.get("image"))]

    for path in [args.mixed_output_jsonl, args.image_output_jsonl, args.report, args.archive_plan_output]:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    with open(args.mixed_output_jsonl, "w", encoding="utf-8") as f:
        for record in mixed_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    with open(args.image_output_jsonl, "w", encoding="utf-8") as f:
        for record in image_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    archive_plan = {
        "sources": {
            "cambrian_capacity_archives": {
                "status": "ready",
                "target_samples": len(image_records),
                "selected_shards": archives,
            }
        }
    }
    with open(args.archive_plan_output, "w", encoding="utf-8") as f:
        json.dump(archive_plan, f, indent=2, ensure_ascii=False)

    output_counts = Counter(record.get("metadata", {}).get("cambrian_category") for record in mixed_records)
    report = {
        "seed": args.seed,
        "target_total": args.target_total,
        "weights": CAMBRIAN7M_WEIGHTS,
        "quotas": quotas,
        "available_records_in_selected_prefixes": dict(sorted(available.items())),
        "output_counts": dict(sorted(output_counts.items())),
        "mixed_output_jsonl": os.path.abspath(args.mixed_output_jsonl),
        "image_output_jsonl": os.path.abspath(args.image_output_jsonl),
        "image_output_count": len(image_records),
        "selected_prefix_category": PREFIX_CATEGORY,
        "selected_archive_count": len(archives),
        "selected_archive_total_gib": round(sum((item.get("expected_size") or 0) for item in archives) / 1024**3, 3),
        "archive_plan_output": os.path.abspath(args.archive_plan_output),
        "skipped_prefixes": dict(skipped_prefixes.most_common()),
        "notes": [
            "Language-only Cambrian records are included in the mixed JSONL but excluded from the image-only JSONL.",
            "The current Loop-LoRA GPU trainer requires target images, so use the image-only JSONL for training.",
            "This is a capacity-limited subset: it matches top-level Cambrian-7M category ratios where possible, not the exact full prefix distribution.",
        ],
    }
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps({"quotas": quotas, "output_counts": report["output_counts"], "image_output_count": len(image_records), "archive_gib": report["selected_archive_total_gib"]}, indent=2))


if __name__ == "__main__":
    main()
