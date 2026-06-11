#!/usr/bin/env python
import argparse
import importlib
import json
import os
import subprocess
import sys
from typing import Dict, List, Tuple


MODULES = [
    "torch",
    "torchvision",
    "numpy",
    "pandas",
    "PIL",
    "tqdm",
    "accelerate",
    "open_clip",
    "clip_benchmark",
    "cv2",
    "modelscope",
    "mmengine",
    "mmdet",
    "mmcv",
]


def import_status(name: str) -> Dict[str, str]:
    try:
        module = importlib.import_module(name)
        return {"ok": True, "version": str(getattr(module, "__version__", ""))}
    except Exception as exc:  # noqa: BLE001 - this is a diagnostic tool
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def mmcv_ext_status() -> Dict[str, str]:
    try:
        importlib.import_module("mmcv._ext")
        return {"ok": True, "version": ""}
    except Exception as exc:  # noqa: BLE001 - this is a diagnostic tool
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_cmd(cmd: List[str], cwd: str) -> Tuple[bool, str]:
    try:
        result = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, timeout=120)
        output = (result.stdout or "") + (result.stderr or "")
        return result.returncode == 0, output[-2000:]
    except Exception as exc:  # noqa: BLE001 - this is a diagnostic tool
        return False, f"{type(exc).__name__}: {exc}"


def file_status(path: str) -> Dict[str, object]:
    exists = os.path.exists(path)
    return {"exists": exists, "path": os.path.abspath(path), "size": os.path.getsize(path) if exists and os.path.isfile(path) else None}


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Scale-RAE eval environment readiness.")
    parser.add_argument("--repo-root", default=os.path.dirname(os.path.dirname(__file__)))
    parser.add_argument("--geneval-repo", default="benchmarks/geneval")
    parser.add_argument("--dpg-repo", default="benchmarks/ELLA")
    parser.add_argument("--detector-dir", default="checkpoints/geneval")
    args = parser.parse_args()

    repo_root = os.path.abspath(args.repo_root)
    geneval_repo = os.path.join(repo_root, args.geneval_repo)
    dpg_repo = os.path.join(repo_root, args.dpg_repo)
    detector_dir = os.path.join(repo_root, args.detector_dir)

    checks = {
        "python": sys.executable,
        "modules": {name: import_status(name) for name in MODULES},
        "native_extensions": {
            "mmcv._ext": mmcv_ext_status(),
        },
        "files": {
            "geneval_metadata": file_status(os.path.join(geneval_repo, "prompts", "evaluation_metadata.jsonl")),
            "geneval_eval_script": file_status(os.path.join(geneval_repo, "evaluation", "evaluate_images.py")),
            "dpg_csv": file_status(os.path.join(dpg_repo, "dpg_bench", "dpg_bench.csv")),
            "dpg_compute_script": file_status(os.path.join(dpg_repo, "dpg_bench", "compute_dpg_bench.py")),
            "geneval_detector": file_status(
                os.path.join(detector_dir, "mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth")
            ),
        },
        "commands": {},
    }

    checks["commands"]["generate_help"] = run_cmd([sys.executable, "eval/generate_for_benchmark.py", "--help"], repo_root)
    checks["commands"]["geneval_official_help"] = run_cmd(
        [sys.executable, os.path.join(geneval_repo, "evaluation", "evaluate_images.py"), "--help"],
        repo_root,
    )
    checks["commands"]["dpg_official_help"] = run_cmd(
        [sys.executable, os.path.join(dpg_repo, "dpg_bench", "compute_dpg_bench.py"), "--help"],
        repo_root,
    )
    checks["commands"]["run_eval_geneval_dry_run"] = run_cmd(
        [
            sys.executable,
            "eval/run_eval.py",
            "--benchmark",
            "geneval",
            "--repo",
            "benchmarks/geneval",
            "--image-dir",
            "outputs/_missing",
            "--output-json",
            "outputs/_missing/results.jsonl",
            "--model-path",
            "checkpoints/geneval",
            "--dry-run",
        ],
        repo_root,
    )
    checks["commands"]["run_eval_dpg_dry_run"] = run_cmd(
        [
            sys.executable,
            "eval/run_eval.py",
            "--benchmark",
            "dpg",
            "--repo",
            "benchmarks/ELLA",
            "--image-dir",
            "outputs/_missing",
            "--output-json",
            "outputs/_missing/dpg.txt",
            "--resolution",
            "512",
            "--dry-run",
        ],
        repo_root,
    )

    module_ok = all(item.get("ok") for item in checks["modules"].values() if item is not None)
    required_files_ok = all(
        checks["files"][key]["exists"]
        for key in ("geneval_metadata", "geneval_eval_script", "dpg_csv", "dpg_compute_script")
    )
    generate_ok = checks["commands"]["generate_help"][0]
    dpg_entry_ok = checks["commands"]["dpg_official_help"][0] and checks["commands"]["run_eval_dpg_dry_run"][0]
    geneval_entry_ok = (
        checks["commands"]["geneval_official_help"][0]
        and checks["commands"]["run_eval_geneval_dry_run"][0]
        and checks["native_extensions"]["mmcv._ext"]["ok"]
    )
    detector_ready = bool(checks["files"]["geneval_detector"]["exists"])
    checks["summary"] = {
        "image_generation_entry_ready": bool(generate_ok),
        "dpg_entry_ready": bool(dpg_entry_ok),
        "geneval_entry_ready": bool(geneval_entry_ok),
        "basic_eval_env_ok": bool(generate_ok and dpg_entry_ok),
        "geneval_full_scoring_ready": bool(module_ok and required_files_ok and geneval_entry_ok and detector_ready),
        "dpg_full_scoring_ready": bool(
            checks["modules"]["modelscope"].get("ok")
            and checks["modules"]["accelerate"].get("ok")
            and checks["files"]["dpg_csv"]["exists"]
            and dpg_entry_ok
        ),
        "note": "GenEval full scoring additionally needs the Mask2Former checkpoint and a non-lite mmcv build for actual detector inference.",
    }

    print(json.dumps(checks, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
