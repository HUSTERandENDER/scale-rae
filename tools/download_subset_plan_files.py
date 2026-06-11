#!/usr/bin/env python
import argparse
import json
import os
import sys
import time
from typing import Any, Dict, Iterable, List, Optional

import requests


def iter_files(plan: Dict[str, Any], source_filter: Optional[str]) -> Iterable[Dict[str, Any]]:
    for source, source_plan in plan.get("sources", {}).items():
        if source_filter and source != source_filter:
            continue
        for item in source_plan.get("selected_shards", []):
            yield item
        jsonl = source_plan.get("jsonl")
        if jsonl:
            yield jsonl


def download_file(
    url: str,
    output_path: str,
    expected_size: Optional[int],
    timeout_seconds: int,
    chunk_size: int,
) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    part_path = output_path + ".part"
    if os.path.exists(output_path) and (expected_size is None or os.path.getsize(output_path) == expected_size):
        return "already_done"

    start_time = time.time()
    attempt = 0
    while True:
        current = os.path.getsize(part_path) if os.path.exists(part_path) else 0
        if expected_size is not None and current == expected_size:
            os.replace(part_path, output_path)
            return "done"
        if timeout_seconds > 0 and time.time() - start_time >= timeout_seconds:
            return f"paused:{current}"

        attempt += 1
        headers = {"Range": f"bytes={current}-"} if current else {}
        print(f"ATTEMPT {attempt} {output_path} resume={current}", flush=True)
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 90)) as response:
                print(
                    f"HTTP {response.status_code} range={response.headers.get('content-range')} "
                    f"len={response.headers.get('content-length')}",
                    flush=True,
                )
                if current and response.status_code != 206:
                    raise RuntimeError("server did not honor Range request")
                response.raise_for_status()
                mode = "ab" if current else "wb"
                last_report = time.time()
                with open(part_path, mode) as f:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if not chunk:
                            continue
                        f.write(chunk)
                        current += len(chunk)
                        now = time.time()
                        if now - last_report >= 30:
                            f.flush()
                            os.fsync(f.fileno())
                            if expected_size:
                                pct = current / expected_size * 100
                                print(f"PROGRESS {current}/{expected_size} ({pct:.2f}%)", flush=True)
                            else:
                                print(f"PROGRESS {current}", flush=True)
                            last_report = now
                        if expected_size is not None and current == expected_size:
                            f.flush()
                            os.fsync(f.fileno())
                            break
                        if timeout_seconds > 0 and now - start_time >= timeout_seconds:
                            f.flush()
                            os.fsync(f.fileno())
                            return f"paused:{current}"
                if expected_size is not None and current == expected_size:
                    os.replace(part_path, output_path)
                    return "done"
        except Exception as exc:  # noqa: BLE001 - retry transient network errors
            print(f"RETRY after {type(exc).__name__}: {exc}", flush=True)
            time.sleep(5)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download files referenced by a Scale-RAE subset plan.")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--source", default=None, help="Optional source name, e.g. flux_synthetic.")
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--timeout-seconds", type=int, default=0, help="0 means no wall-clock pause.")
    parser.add_argument("--chunk-mib", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.plan, "r", encoding="utf-8") as f:
        plan = json.load(f)
    files: List[Dict[str, Any]] = list(iter_files(plan, args.source))
    if args.max_files is not None:
        files = files[: args.max_files]
    if not files:
        raise SystemExit("No downloadable files found for the requested source.")

    chunk_size = args.chunk_mib * 1024 * 1024
    for index, item in enumerate(files, 1):
        url = item.get("url")
        output_path = item.get("local_path")
        if not url or not output_path:
            print(f"SKIP item without url/local_path: {item}", file=sys.stderr)
            continue
        result = download_file(url, output_path, item.get("expected_size"), args.timeout_seconds, chunk_size)
        print(f"{index}/{len(files)} {result}: {output_path}", flush=True)
        if result.startswith("paused:"):
            break


if __name__ == "__main__":
    main()
