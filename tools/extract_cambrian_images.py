#!/usr/bin/env python
import argparse
import json
import os
import tarfile
from collections import defaultdict
from typing import Any, Dict, List


def normalize_image(value: Any) -> str:
    if isinstance(value, list):
        value = value[0]
    return str(value).replace("\\", "/")


def original_image(record: Dict[str, Any]) -> str:
    metadata = record.get("metadata", {})
    if isinstance(metadata, dict) and metadata.get("original_image"):
        return normalize_image(metadata["original_image"])
    image = normalize_image(record["image"])
    prefix = "cambrian7m_capacity/"
    return image[len(prefix) :] if image.startswith(prefix) else image


def archive_prefix(path: str) -> str:
    if ".tar.gz_part" in path:
        return path.split(".tar.gz_part", 1)[0]
    if path.endswith(".tar.gz"):
        return path[: -len(".tar.gz")]
    return os.path.splitext(os.path.basename(path))[0]


def load_records(path: str) -> List[Dict[str, Any]]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract selected Cambrian images from downloaded archives.")
    parser.add_argument("--image-jsonl", required=True)
    parser.add_argument("--archive-plan", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--report", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_records(args.image_jsonl)
    with open(args.archive_plan, "r", encoding="utf-8") as f:
        archive_plan = json.load(f)
    archives = archive_plan["sources"]["cambrian_capacity_archives"]["selected_shards"]

    by_prefix: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_prefix[original_image(record).split("/", 1)[0]].append(record)

    extracted = 0
    already_existing = 0
    missing = []
    os.makedirs(args.image_root, exist_ok=True)

    for archive in archives:
        local_path = archive["local_path"]
        prefix = archive_prefix(archive["path"])
        wanted = by_prefix.get(prefix, [])
        if not wanted:
            continue
        print(f"EXTRACT {len(wanted)} requested images from {local_path}", flush=True)
        wanted_by_original = {original_image(record): record for record in wanted}
        with tarfile.open(local_path, "r:*") as tar:
            members = {member.name.replace("\\", "/"): member for member in tar.getmembers() if member.isfile()}
            for source_path, record in wanted_by_original.items():
                rel_output = normalize_image(record["image"])
                output_path = os.path.join(args.image_root, rel_output.replace("/", os.sep))
                if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                    already_existing += 1
                    continue

                member = members.get(source_path) or members.get(source_path.lstrip("/"))
                if member is None:
                    basename = os.path.basename(source_path)
                    candidates = [member for name, member in members.items() if os.path.basename(name) == basename]
                    member = candidates[0] if len(candidates) == 1 else None
                if member is None:
                    missing.append(source_path)
                    continue

                os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
                file_obj = tar.extractfile(member)
                if file_obj is None:
                    missing.append(source_path)
                    continue
                with open(output_path, "wb") as f:
                    while True:
                        chunk = file_obj.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                extracted += 1

    report = {
        "image_jsonl": os.path.abspath(args.image_jsonl),
        "image_root": os.path.abspath(args.image_root),
        "requested": len(records),
        "extracted": extracted,
        "already_existing": already_existing,
        "available": extracted + already_existing,
        "missing": missing,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(
        json.dumps(
            {
                "requested": len(records),
                "extracted": extracted,
                "already_existing": already_existing,
                "available": extracted + already_existing,
                "missing": len(missing),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
