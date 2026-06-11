#!/usr/bin/env python
import argparse
import json
import math
import os
import random
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests


STAGE1_SOURCE_WEIGHTS = {
    "blip3o_web": 39_000_000,
    "flux_synthetic": 24_700_000,
    "cambrian7m": 7_000_000,
}

BLIP3O_PUBLIC_SPLIT_WEIGHTS = {
    "BLIP3o/BLIP3o-Pretrain-Long-Caption": 27_000_000,
    "BLIP3o/BLIP3o-Pretrain-Short-Caption": 5_000_000,
    "BLIP3o/BLIP3o-Pretrain-JourneyDB": 4_000_000,
}

BLIP3O_PUBLIC_SPLIT_SAMPLES_PER_TAR = {
    "BLIP3o/BLIP3o-Pretrain-Long-Caption": 9_700,
    "BLIP3o/BLIP3o-Pretrain-Short-Caption": 2_600,
    "BLIP3o/BLIP3o-Pretrain-JourneyDB": 10_000,
}

HF_MIRROR = "https://hf-mirror.com"


def largest_remainder_counts(weights: Dict[str, int], target_total: int) -> Dict[str, int]:
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("weights must sum to a positive value")

    raw = {key: weights[key] * target_total / total for key in weights}
    counts = {key: int(math.floor(value)) for key, value in raw.items()}
    remaining = target_total - sum(counts.values())
    order = sorted(weights, key=lambda key: raw[key] - counts[key], reverse=True)
    for key in order[:remaining]:
        counts[key] += 1
    return counts


def hf_headers() -> Dict[str, str]:
    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    )
    return {"Authorization": f"Bearer {token}"} if token else {}


def parse_next_link(link_header: str) -> Optional[str]:
    match = re.search(r'<([^>]+)>;\s*rel="next"', link_header or "")
    if not match:
        return None
    return match.group(1).replace("https://huggingface.co", HF_MIRROR)


def list_dataset_tree(repo_id: str, timeout: int = 60) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    url: Optional[str] = f"{HF_MIRROR}/api/datasets/{repo_id}/tree/main?recursive=True&expand=True"
    items: List[Dict[str, Any]] = []
    error: Optional[str] = None
    while url:
        try:
            response = requests.get(url, headers=hf_headers(), timeout=timeout)
            if response.status_code != 200:
                return items, f"HTTP {response.status_code}: {response.text[:300]}"
            page_items = response.json()
            if not isinstance(page_items, list):
                return items, f"Unexpected response: {str(page_items)[:300]}"
            items.extend(item for item in page_items if isinstance(item, dict))
            url = parse_next_link(response.headers.get("Link", ""))
        except Exception as exc:  # noqa: BLE001 - report network errors in the plan
            error = f"{type(exc).__name__}: {exc}"
            break
    return items, error


def file_url(repo_id: str, path: str) -> str:
    return f"{HF_MIRROR}/datasets/{repo_id}/resolve/main/{path}?download=true"


def parse_flux_folder_weight(folder: str) -> Optional[int]:
    match = re.search(r"flux_training_(\d+)_(\d+)m", folder)
    if not match:
        return None
    major, minor = match.groups()
    return int(major) * 1_000_000 + int(minor.ljust(2, "0")[:2]) * 10_000


def local_path_for_dataset(root: str, repo_id: str, path: str) -> str:
    repo_safe = {
        "nyu-visionx/scale-rae-data": "scale-rae-data",
        "nyu-visionx/Cambrian-10M": "Cambrian-10M",
        "BLIP3o/datasets": "BLIP3o_datasets",
        "BLIP3o/BLIP3o-Pretrain-Long-Caption": "BLIP3o-Pretrain-Long-Caption",
        "BLIP3o/BLIP3o-Pretrain-Short-Caption": "BLIP3o-Pretrain-Short-Caption",
        "BLIP3o/BLIP3o-Pretrain-JourneyDB": "BLIP3o-Pretrain-JourneyDB",
    }.get(repo_id, repo_id.replace("/", "_"))
    return os.path.join(root, repo_safe, path.replace("/", os.sep))


def select_flux_shards(
    files: Iterable[Dict[str, Any]],
    target: int,
    seed: int,
    raw_root: str,
    samples_per_tar: int,
    min_tar_size: int,
) -> Dict[str, Any]:
    by_folder: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for file_info in files:
        path = str(file_info.get("path", ""))
        if not path.endswith(".tar") or not path.startswith("flux_training_"):
            continue
        if int(file_info.get("size") or 0) < min_tar_size:
            continue
        folder = path.split("/", 1)[0]
        by_folder[folder].append(file_info)

    if not by_folder:
        return {"status": "no_tars_found", "selected_shards": [], "target_samples": target}

    folder_weights = {}
    for folder, folder_files in by_folder.items():
        folder_weights[folder] = parse_flux_folder_weight(folder) or len(folder_files) * samples_per_tar
    folder_targets = largest_remainder_counts(folder_weights, target)

    rng = random.Random(seed)
    selected: List[Dict[str, Any]] = []
    for folder in sorted(by_folder):
        folder_files = list(by_folder[folder])
        existing_files = [
            item
            for item in folder_files
            if os.path.exists(local_path_for_dataset(raw_root, "nyu-visionx/scale-rae-data", item["path"]))
        ]
        missing_files = [
            item
            for item in folder_files
            if not os.path.exists(local_path_for_dataset(raw_root, "nyu-visionx/scale-rae-data", item["path"]))
        ]
        existing_files.sort(key=lambda item: item["path"])
        rng.shuffle(missing_files)
        folder_files = existing_files + missing_files
        remaining = folder_targets[folder]
        for file_info in folder_files:
            if remaining <= 0:
                break
            take = min(samples_per_tar, remaining)
            path = file_info["path"]
            selected.append(
                {
                    "path": path,
                    "url": file_url("nyu-visionx/scale-rae-data", path),
                    "local_path": local_path_for_dataset(raw_root, "nyu-visionx/scale-rae-data", path),
                    "expected_size": file_info.get("size"),
                    "take_samples": take,
                    "source_folder": folder,
                }
            )
            remaining -= take

    return {
        "status": "ready",
        "repo_id": "nyu-visionx/scale-rae-data",
        "target_samples": target,
        "folder_targets": dict(sorted(folder_targets.items())),
        "samples_per_tar_assumption": samples_per_tar,
        "selected_shards": selected,
        "selected_shard_count": len(selected),
        "planned_samples": sum(item["take_samples"] for item in selected),
    }


def select_generic_wds_shards(
    repo_id: str,
    files: Iterable[Dict[str, Any]],
    target: int,
    seed: int,
    raw_root: str,
    samples_per_tar: int,
    min_tar_size: int,
) -> Dict[str, Any]:
    tar_files = [
        file_info
        for file_info in files
        if str(file_info.get("path", "")).endswith((".tar", ".tar.gz"))
        and int(file_info.get("size") or 0) >= min_tar_size
    ]
    if not tar_files:
        return {
            "status": "no_tars_found",
            "repo_id": repo_id,
            "target_samples": target,
            "selected_shards": [],
        }

    rng = random.Random(seed)
    existing_files = [
        item for item in tar_files if os.path.exists(local_path_for_dataset(raw_root, repo_id, item["path"]))
    ]
    missing_files = [
        item for item in tar_files if not os.path.exists(local_path_for_dataset(raw_root, repo_id, item["path"]))
    ]
    existing_files.sort(key=lambda item: item["path"])
    rng.shuffle(missing_files)
    tar_files = existing_files + missing_files
    selected: List[Dict[str, Any]] = []
    remaining = target
    for file_info in tar_files:
        if remaining <= 0:
            break
        take = min(samples_per_tar, remaining)
        path = file_info["path"]
        selected.append(
            {
                "path": path,
                "url": file_url(repo_id, path),
                "local_path": local_path_for_dataset(raw_root, repo_id, path),
                "expected_size": file_info.get("size"),
                "take_samples": take,
            }
        )
        remaining -= take

    return {
        "status": "ready",
        "repo_id": repo_id,
        "target_samples": target,
        "samples_per_tar_assumption": samples_per_tar,
        "selected_shards": selected,
        "selected_shard_count": len(selected),
        "planned_samples": sum(item["take_samples"] for item in selected),
    }


def select_blip3o_public_split_shards(
    target: int,
    seed: int,
    raw_root: str,
    samples_per_tar: int,
    min_tar_size: int,
) -> Dict[str, Any]:
    split_targets = largest_remainder_counts(BLIP3O_PUBLIC_SPLIT_WEIGHTS, target)
    selected: List[Dict[str, Any]] = []
    split_reports: Dict[str, Any] = {}

    for repo_id, repo_target in split_targets.items():
        items, error = list_dataset_tree(repo_id)
        files = [item for item in items if item.get("type") == "file"]
        if error:
            split_reports[repo_id] = {
                "status": "error",
                "target_samples": repo_target,
                "error": error,
            }
            continue

        repo_plan = select_generic_wds_shards(
            repo_id,
            files,
            repo_target,
            seed,
            raw_root,
            BLIP3O_PUBLIC_SPLIT_SAMPLES_PER_TAR.get(repo_id, samples_per_tar),
            min_tar_size,
        )
        split_reports[repo_id] = repo_plan
        selected.extend(repo_plan.get("selected_shards", []))

    status = "ready" if sum(item.get("take_samples", 0) for item in selected) == target else "partial"
    return {
        "status": status,
        "repo_id": "BLIP3o public split",
        "target_samples": target,
        "split_weights": BLIP3O_PUBLIC_SPLIT_WEIGHTS,
        "split_targets": split_targets,
        "selected_shards": selected,
        "selected_shard_count": len(selected),
        "planned_samples": sum(item.get("take_samples", 0) for item in selected),
        "splits": split_reports,
        "note": (
            "BLIP3o/datasets returns 401 without auth. This plan uses the public split repos "
            "BLIP3o-Pretrain-Long-Caption, Short-Caption, and JourneyDB instead."
        ),
    }


def cambrian_plan(files: Iterable[Dict[str, Any]], target: int, raw_root: str) -> Dict[str, Any]:
    by_path = {str(file_info.get("path")): file_info for file_info in files}
    json_path = "jsons/Cambrian7M.jsonl"
    json_info = by_path.get(json_path)
    archives = [
        file_info
        for file_info in files
        if str(file_info.get("path", "")).endswith((".tar.gz", ".tar.gz_part1", ".tar.gz_part2"))
        or ".tar.gz_part" in str(file_info.get("path", ""))
    ]
    return {
        "status": "ready" if json_info else "missing_cambrian7m_jsonl",
        "repo_id": "nyu-visionx/Cambrian-10M",
        "target_samples": target,
        "jsonl": {
            "path": json_path,
            "url": file_url("nyu-visionx/Cambrian-10M", json_path),
            "local_path": local_path_for_dataset(raw_root, "nyu-visionx/Cambrian-10M", json_path),
            "expected_size": json_info.get("size") if json_info else None,
        },
        "image_archive_count": len(archives),
        "image_archives": [
            {
                "path": item["path"],
                "url": file_url("nyu-visionx/Cambrian-10M", item["path"]),
                "local_path": local_path_for_dataset(raw_root, "nyu-visionx/Cambrian-10M", item["path"]),
                "expected_size": item.get("size"),
            }
            for item in sorted(archives, key=lambda x: x["path"])
        ],
        "note": "Sample Cambrian7M.jsonl first; then download only image archives referenced by sampled image paths.",
    }


def build_plan(args: argparse.Namespace) -> Dict[str, Any]:
    source_targets = largest_remainder_counts(STAGE1_SOURCE_WEIGHTS, args.target_total)
    plan: Dict[str, Any] = {
        "seed": args.seed,
        "target_total": args.target_total,
        "source_weights": STAGE1_SOURCE_WEIGHTS,
        "source_targets": source_targets,
        "raw_root": args.raw_root,
        "sources": {},
    }

    flux_items, flux_error = list_dataset_tree("nyu-visionx/scale-rae-data")
    flux_files = [item for item in flux_items if item.get("type") == "file"]
    if flux_error:
        plan["sources"]["flux_synthetic"] = {"status": "error", "error": flux_error}
    else:
        plan["sources"]["flux_synthetic"] = select_flux_shards(
            flux_files,
            source_targets["flux_synthetic"],
            args.seed,
            args.raw_root,
            args.samples_per_tar,
            args.min_tar_size,
        )

    plan["sources"]["blip3o_web"] = select_blip3o_public_split_shards(
        source_targets["blip3o_web"],
        args.seed,
        args.raw_root,
        args.samples_per_tar,
        args.min_tar_size,
    )

    cambrian_items, cambrian_error = list_dataset_tree("nyu-visionx/Cambrian-10M")
    cambrian_files = [item for item in cambrian_items if item.get("type") == "file"]
    if cambrian_error:
        plan["sources"]["cambrian7m"] = {"status": "error", "error": cambrian_error}
    else:
        plan["sources"]["cambrian7m"] = cambrian_plan(cambrian_files, source_targets["cambrian7m"], args.raw_root)

    return plan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a proportional Scale-RAE Stage-1 subset plan.")
    parser.add_argument("--target-total", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples-per-tar", type=int, default=10_000)
    parser.add_argument("--min-tar-size", type=int, default=100 * 1024 * 1024)
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument("--output", default="data/subsets/scale_rae_stage1_200k_plan.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plan = build_plan(args)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2, ensure_ascii=False)
    print(json.dumps(plan["source_targets"], indent=2, ensure_ascii=False))
    for source, source_plan in plan["sources"].items():
        print(f"{source}: {source_plan.get('status')} target={source_plan.get('target_samples')}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
