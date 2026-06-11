#!/usr/bin/env python
import argparse
import json
import os
import random
import tarfile
from typing import Any, Dict, Iterable, List


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
META_EXTS = (".json", ".txt")


def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value)


def selected_shards(plan: Dict[str, Any], source: str) -> Iterable[Dict[str, Any]]:
    source_plan = plan.get("sources", {}).get(source, {})
    for item in source_plan.get("selected_shards", []):
        yield item


def choose_members(tar: tarfile.TarFile, take: int, seed: int, tar_path: str) -> List[tarfile.TarInfo]:
    by_stem: Dict[str, tarfile.TarInfo] = {}
    for member in tar.getmembers():
        if not member.isfile():
            continue
        stem, ext = os.path.splitext(member.name)
        if ext not in META_EXTS:
            continue
        if stem not in by_stem or ext == ".json":
            by_stem[stem] = member

    meta_members = sorted(by_stem.values(), key=lambda member: member.name)
    if take >= len(meta_members):
        return meta_members
    rng = random.Random(f"{seed}:{tar_path}")
    return sorted(rng.sample(meta_members, take), key=lambda member: member.name)


def read_json_member(tar: tarfile.TarFile, member: tarfile.TarInfo) -> Dict[str, Any]:
    file_obj = tar.extractfile(member)
    if file_obj is None:
        raise ValueError(f"Could not extract {member.name}")
    payload = file_obj.read().decode("utf-8").strip()
    if member.name.endswith(".json"):
        return json.loads(payload)
    return {
        "conversations": [
            {"from": "human", "value": payload},
            {"from": "gpt", "value": "Here you go:\n<image>"},
        ],
        "metadata": {},
    }


def find_image_member(tar: tarfile.TarFile, record: Dict[str, Any], json_member_name: str) -> tarfile.TarInfo:
    candidates = []
    image_filename = record.get("image_filename") or record.get("image")
    if image_filename:
        candidates.append(str(image_filename))
    stem = os.path.splitext(json_member_name)[0]
    candidates.extend(stem + ext for ext in IMAGE_EXTS)

    for candidate in candidates:
        try:
            member = tar.getmember(candidate)
            if member.isfile():
                return member
        except KeyError:
            continue
    raise FileNotFoundError(f"No image found for {json_member_name}")


def extract_image(tar: tarfile.TarFile, member: tarfile.TarInfo, output_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    file_obj = tar.extractfile(member)
    if file_obj is None:
        raise ValueError(f"Could not extract {member.name}")
    with open(output_path, "wb") as f:
        while True:
            chunk = file_obj.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract selected WDS tar samples to JSONL + image files.")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--source", default="flux_synthetic")
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.plan, "r", encoding="utf-8") as f:
        plan = json.load(f)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_jsonl)), exist_ok=True)
    os.makedirs(args.image_root, exist_ok=True)
    written = 0

    with open(args.output_jsonl, "w", encoding="utf-8") as out:
        for shard in selected_shards(plan, args.source):
            if args.limit is not None and written >= args.limit:
                break
            tar_path = shard["local_path"]
            if not os.path.exists(tar_path):
                print(f"SKIP missing tar: {tar_path}", flush=True)
                continue
            take = int(shard.get("take_samples") or 0)
            if args.limit is not None:
                take = min(take, args.limit - written)
            print(f"EXTRACT {take} from {tar_path}", flush=True)
            with tarfile.open(tar_path, "r:*") as tar:
                for json_member in choose_members(tar, take, args.seed, tar_path):
                    record = read_json_member(tar, json_member)
                    image_member = find_image_member(tar, record, json_member.name)
                    ext = os.path.splitext(image_member.name)[1] or ".png"
                    shard_name = safe_name(os.path.splitext(os.path.basename(tar_path))[0])
                    sample_name = safe_name(os.path.splitext(os.path.basename(json_member.name))[0])
                    rel_image = os.path.join(args.source, shard_name, sample_name + ext)
                    abs_image = os.path.join(args.image_root, rel_image)
                    extract_image(tar, image_member, abs_image)

                    output_record = dict(record)
                    output_record["image"] = rel_image.replace(os.sep, "/")
                    output_record.setdefault("metadata", {})
                    if isinstance(output_record["metadata"], dict):
                        output_record["metadata"].update(
                            {
                                "source": args.source,
                                "original_tar": shard.get("path") or tar_path,
                                "original_json": json_member.name,
                            }
                        )
                    out.write(json.dumps(output_record, ensure_ascii=False) + "\n")
                    written += 1
                    if args.limit is not None and written >= args.limit:
                        break

    print(json.dumps({"output_jsonl": args.output_jsonl, "image_root": args.image_root, "written": written}, indent=2))


if __name__ == "__main__":
    main()
