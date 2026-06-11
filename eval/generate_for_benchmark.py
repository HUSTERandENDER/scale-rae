#!/usr/bin/env python
import argparse
import json
import os
import sys
from typing import Any, Dict, Iterable, List, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(__file__))
if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)

import torch

from inference.cli import (
    DEFAULT_DECODER_REPO,
    DEFAULT_MODEL_PATH,
    _common_gen_kwargs,
    apply_loop_lora_args,
    build_decoder,
    build_prompt,
    decode_image_embeds,
    load_model,
    prepare_special_token_ids,
    set_seed,
    tokenize_prompt,
)


def read_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        return records
    if text[0] == "[":
        payload = json.loads(text)
        if not isinstance(payload, list):
            raise ValueError(f"Expected a JSON list in {path}")
        return payload
    for line in text.splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def prompt_from_record(record: Dict[str, Any], prompt_key: str) -> str:
    value = record
    for part in prompt_key.split("."):
        if not isinstance(value, dict) or part not in value:
            value = None
            break
        value = value[part]
    if value is None:
        for key in ("prompt", "text", "caption"):
            if key in record:
                value = record[key]
                break
    if value is None:
        raise KeyError(f"Prompt key `{prompt_key}` not found in record: {record}")
    return str(value)


def write_jsonl(path: str, records: Iterable[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_benchmark_images(
    images,
    output_dir: str,
    benchmark: str,
    prompt_index: int,
    sample_index: int,
) -> List[str]:
    paths: List[str] = []
    if benchmark == "geneval":
        sample_dir = os.path.join(output_dir, f"{prompt_index:05d}", "samples")
        os.makedirs(sample_dir, exist_ok=True)
        for offset, image in enumerate(images):
            path = os.path.join(sample_dir, f"{sample_index + offset:05d}.png")
            image.save(path)
            paths.append(path)
        return paths

    os.makedirs(output_dir, exist_ok=True)
    for offset, image in enumerate(images):
        path = os.path.join(output_dir, f"{prompt_index:05d}_{sample_index + offset:02d}.png")
        image.save(path)
        paths.append(path)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate images for GenEval, DPG-Bench, or a JSONL prompt set.")
    parser.add_argument("--benchmark", choices=["geneval", "dpg", "jsonl"], default="jsonl")
    parser.add_argument("--metadata-file", required=True, help="Prompt metadata JSON or JSONL.")
    parser.add_argument("--prompt-key", default="prompt")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--decoder-repo", default=DEFAULT_DECODER_REPO)
    parser.add_argument("--guidance-level", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--num-images-per-prompt", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-decoder", action="store_true")
    parser.add_argument("--loop-lora-path", default=None)
    parser.add_argument("--loop-start", type=int, default=8)
    parser.add_argument("--loop-end", type=int, default=11)
    parser.add_argument("--loop-k", type=int, default=None)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = read_json_or_jsonl(args.metadata_file)
    if args.limit is not None:
        records = records[: args.limit]

    set_seed(args.seed)
    tokenizer, model, _image_processor, _context_len = load_model(args.model_path)
    loop_lora_info = apply_loop_lora_args(model, args)
    start_id, end_id, eos_id = prepare_special_token_ids(tokenizer)
    decoder_bundle = None
    if not args.skip_decoder:
        decoder_bundle = build_decoder(model, model_path=args.model_path, decoder_repo_id=args.decoder_repo)

    output_records: List[Dict[str, Any]] = []
    for prompt_index, record in enumerate(records):
        prompt_text = prompt_from_record(record, args.prompt_key)
        prompt = build_prompt(prompt_text, model_config=model.config, with_image=False)
        input_ids = tokenize_prompt(prompt, tokenizer, device=model.device)

        generated_paths: List[str] = []
        for sample_index in range(args.num_images_per_prompt):
            set_seed(args.seed + prompt_index * 1000 + sample_index)
            with torch.inference_mode():
                _output_ids, image_embeds = model.generate(
                    input_ids,
                    images=None,
                    **_common_gen_kwargs(start_id, end_id, eos_id, args.guidance_level, args.max_new_tokens),
                )

            if image_embeds is None or decoder_bundle is None:
                continue
            images = decode_image_embeds(model, image_embeds, decoder_bundle)
            generated_paths.extend(
                save_benchmark_images(
                    images,
                    args.output_dir,
                    args.benchmark,
                    prompt_index=prompt_index,
                    sample_index=sample_index,
                )
            )

        out_record = dict(record)
        out_record["prompt"] = prompt_text
        out_record["image_paths"] = [os.path.abspath(path) for path in generated_paths]
        out_record["prompt_index"] = prompt_index
        if loop_lora_info:
            out_record["loop_lora"] = loop_lora_info
        output_records.append(out_record)

    write_jsonl(os.path.join(args.output_dir, "metadata.jsonl"), output_records)
    print(f"Wrote {len(output_records)} metadata records to {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
