#!/usr/bin/env python
import argparse
import os
import subprocess
import sys
from typing import List, Optional, Sequence, Union


Command = Union[str, Sequence[str]]


def default_geneval_command(repo: str, image_dir: str, output_json: Optional[str], model_path: Optional[str]) -> List[str]:
    script = os.path.join(repo, "evaluation", "evaluate_images.py")
    cmd = [sys.executable, script, image_dir]
    if output_json:
        cmd.extend(["--outfile", output_json])
    if model_path:
        cmd.extend(["--model-path", model_path])
    return cmd


def default_dpg_command(repo: str, image_dir: str, resolution: int, output_json: Optional[str]) -> List[str]:
    csv_path = os.path.join(repo, "dpg_bench", "dpg_bench.csv")
    if os.name == "nt":
        script = os.path.join(repo, "dpg_bench", "compute_dpg_bench.py")
        cmd = [
            sys.executable,
            script,
            "--image-root-path",
            image_dir,
            "--resolution",
            str(resolution),
            "--csv",
            csv_path,
        ]
        if output_json:
            cmd.extend(["--res-path", output_json])
        return cmd

    script = os.path.join(repo, "dpg_bench", "dist_eval.sh")
    if os.path.exists(script):
        return ["bash", script, image_dir, str(resolution)]
    script = os.path.join(repo, "dpg_bench", "evaluate.py")
    cmd = [sys.executable, script, "--image_dir", image_dir, "--resolution", str(resolution), "--csv", csv_path]
    if output_json:
        cmd.extend(["--output", output_json])
    return cmd


def render_template(template: str, args: argparse.Namespace) -> str:
    return template.format(
        repo=args.repo,
        image_dir=args.image_dir,
        output_json=args.output_json or "",
        resolution=args.resolution,
        model_path=args.model_path or "",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run external GenEval or DPG-Bench evaluation scripts.")
    parser.add_argument("--benchmark", choices=["geneval", "dpg"], required=True)
    parser.add_argument("--image-dir", required=True, help="Generated image directory.")
    parser.add_argument("--repo", required=True, help="Path to the official benchmark repository.")
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--model-path", default=None, help="Object-detector folder for GenEval.")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--command-template", default=None, help="Optional shell command template.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def print_command(cmd: Command) -> None:
    if isinstance(cmd, str):
        print(cmd)
    else:
        print(" ".join(str(part) for part in cmd))


def main() -> None:
    args = parse_args()
    if args.command_template:
        cmd: Command = render_template(args.command_template, args)
    elif args.benchmark == "geneval":
        cmd = default_geneval_command(args.repo, args.image_dir, args.output_json, args.model_path)
    else:
        cmd = default_dpg_command(args.repo, args.image_dir, args.resolution, args.output_json)

    print_command(cmd)
    if args.dry_run:
        return

    if isinstance(cmd, str):
        subprocess.run(cmd, shell=True, check=True)
    else:
        subprocess.run(list(cmd), check=True)


if __name__ == "__main__":
    main()
