#!/usr/bin/env python
import argparse
import json
import os
import sys
from dataclasses import asdict
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from inference.utils.load_model import load_scale_rae_model
from scale_rae.constants import DEFAULT_IMAGE_TOKEN, IMAGE_PLACEHOLDER
from scale_rae.conversation import conv_templates
from scale_rae.model.loop_lora import (
    LoRALinear,
    LoopLoRAConfig,
    configure_loop_lora,
    loop_lora_parameters,
    save_loop_lora,
)


class JsonlImagePromptDataset(Dataset):
    def __init__(
        self,
        jsonl_path: str,
        image_root: Optional[str] = None,
        prompt_key: str = "prompt",
        image_key: str = "image",
        limit: Optional[int] = None,
    ) -> None:
        self.jsonl_path = jsonl_path
        self.image_root = image_root
        self.prompt_key = prompt_key
        self.image_key = image_key
        self.records: List[Dict[str, Any]] = []

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.records.append(json.loads(line))
                if limit is not None and len(self.records) >= limit:
                    break

        if not self.records:
            raise ValueError(f"No records found in {jsonl_path}")

    def __len__(self) -> int:
        return len(self.records)

    def _get_nested(self, record: Dict[str, Any], key: str) -> Optional[Any]:
        value: Any = record
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return None
            value = value[part]
        return value

    def _extract_prompt(self, record: Dict[str, Any]) -> str:
        value = self._get_nested(record, self.prompt_key)
        if value is None:
            for key in ("prompt", "caption", "text"):
                if key in record:
                    value = record[key]
                    break

        if value is None and isinstance(record.get("conversations"), list):
            for message in record["conversations"]:
                role = message.get("from") or message.get("role")
                if role in ("human", "user"):
                    value = message.get("value") or message.get("content")
                    break

        if value is None:
            raise KeyError(f"Could not find prompt in record: {record}")

        return str(value).replace(DEFAULT_IMAGE_TOKEN, "").replace(IMAGE_PLACEHOLDER, "").strip()

    def _extract_image_path(self, record: Dict[str, Any]) -> str:
        value = self._get_nested(record, self.image_key)
        if value is None:
            for key in ("image", "image_path", "file_name", "filename", "path"):
                if key in record:
                    value = record[key]
                    break
        if isinstance(value, list):
            value = value[0]
        if value is None:
            raise KeyError(f"Could not find image path in record: {record}")

        path = str(value)
        if self.image_root and not os.path.isabs(path):
            path = os.path.join(self.image_root, path)
        return path

    def __getitem__(self, index: int) -> Dict[str, str]:
        record = self.records[index]
        return {
            "prompt": self._extract_prompt(record),
            "image_path": self._extract_image_path(record),
        }


def collate_batch(batch: List[Dict[str, str]]) -> Dict[str, List[str]]:
    return {
        "prompts": [item["prompt"] for item in batch],
        "image_paths": [item["image_path"] for item in batch],
    }


def load_config(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def expand_path_arg(value: Optional[str], arg_name: str) -> Optional[str]:
    if value is None:
        return None
    expanded = os.path.expanduser(os.path.expandvars(value))
    if "$" in expanded or "%" in expanded:
        raise SystemExit(
            f"{arg_name} contains an unresolved environment variable: {value}. "
            "Set the variable or use an absolute path."
        )
    return expanded


def resolve_dtype(name: str) -> torch.dtype:
    dtype_map = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    try:
        return dtype_map[name.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported dtype: {name}") from exc


def dtype_name(dtype: torch.dtype) -> str:
    if dtype == torch.float16:
        return "float16"
    if dtype == torch.bfloat16:
        return "bfloat16"
    return "float32"


def module_device_dtype(module: torch.nn.Module) -> str:
    param = next(module.parameters(), None)
    if param is not None:
        return f"device={param.device}, dtype={param.dtype}"
    buffer = next(module.buffers(), None)
    if buffer is not None:
        return f"device={buffer.device}, dtype={buffer.dtype}"
    return "device=unknown, dtype=unknown"


def build_training_prompt(prompt_text: str, assistant_prefix: str) -> str:
    conv = conv_templates["qwen_2"].copy()
    conv.append_message(conv.roles[0], prompt_text)
    conv.append_message(conv.roles[1], assistant_prefix)
    return conv.get_prompt()


def tokenize_text_prompts(tokenizer, prompts: List[str], device: torch.device) -> Dict[str, torch.Tensor]:
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    encoded = tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False)
    return {
        "input_ids": encoded["input_ids"].to(device),
        "attention_mask": encoded["attention_mask"].to(device),
    }


def preprocess_images(image_paths: List[str], image_processor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    tensors = []
    for path in image_paths:
        image = Image.open(path).convert("RGB")
        pixel_values = image_processor[0].preprocess(image, return_tensors="pt")["pixel_values"][0]
        tensors.append(pixel_values)
    return torch.stack(tensors, dim=0).to(device=device, dtype=dtype)


def set_lora_train_mode(model: torch.nn.Module) -> None:
    model.eval()
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.train()


@torch.no_grad()
def encode_target_features(model, image_tensor: torch.Tensor) -> torch.Tensor:
    vision_towers = model.get_vision_tower_aux_list()
    if not vision_towers:
        raise RuntimeError("Model does not expose a vision tower.")
    tower = vision_towers[0]
    tower_dtype = getattr(tower, "dtype", image_tensor.dtype)
    features = tower(image_tensor.to(dtype=tower_dtype))
    if isinstance(features, list):
        features = features[0]
    return features.detach()


@torch.no_grad()
def encode_prompt_latents(model, tokenizer, prompts: List[str], assistant_prefix: str, device: torch.device) -> torch.Tensor:
    base_model = model.get_model()
    if getattr(base_model, "latent_queries", None) is None:
        raise RuntimeError("Model config does not expose latent_queries; Loop-LoRA GPU trainer expects query mode.")

    text_prompts = [build_training_prompt(prompt, assistant_prefix) for prompt in prompts]
    tokenized = tokenize_text_prompts(tokenizer, text_prompts, device=device)
    text_embeds = base_model.embed_tokens(tokenized["input_ids"])

    latent_queries = base_model.latent_queries.to(device=device, dtype=text_embeds.dtype)
    latent_queries = latent_queries.unsqueeze(0).expand(text_embeds.shape[0], -1, -1)

    inputs_embeds = torch.cat([text_embeds, latent_queries], dim=1)
    query_attention = torch.ones(
        (text_embeds.shape[0], latent_queries.shape[1]),
        device=device,
        dtype=tokenized["attention_mask"].dtype,
    )
    attention_mask = torch.cat([tokenized["attention_mask"], query_attention], dim=1)

    outputs = base_model(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        use_cache=False,
        output_attentions=False,
        output_hidden_states=False,
        return_dict=True,
    )
    hidden = outputs.last_hidden_state[:, -latent_queries.shape[1] :, :]
    if getattr(model, "use_diff_head_projector", False):
        hidden = model.diff_head_projector(hidden)
    return hidden.detach()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal GPU Loop-LoRA training for Scale-RAE diffusion head.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--train-jsonl", default=None)
    parser.add_argument("--image-root", default=None)
    parser.add_argument("--prompt-key", default="prompt")
    parser.add_argument("--image-key", default="image")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--assistant-prefix", default="Here you go:\n")
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--dtype",
        choices=("float32", "fp32", "float16", "fp16", "bfloat16", "bf16"),
        default="float32",
        help="Requested model load dtype. Current Scale-RAE builder may keep some modules in float32.",
    )
    parser.add_argument(
        "--dry-run-load",
        action="store_true",
        help="Load the checkpoint, build the training network, inject Loop-LoRA, then exit before training.",
    )
    parser.add_argument(
        "--skip-vision-tower-load",
        action="store_true",
        help="Skip loading frozen vision tower weights. Useful for validating the trainable Qwen/DiT checkpoint path on low-memory machines.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--log-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loop-start", type=int, default=8)
    parser.add_argument("--loop-end", type=int, default=11)
    parser.add_argument("--loop-k", type=int, default=2)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    args = parser.parse_args()
    args._cli_keys = {
        item[2:].split("=", 1)[0].replace("-", "_")
        for item in sys.argv[1:]
        if item.startswith("--")
    }
    return args


def merge_config(args: argparse.Namespace) -> argparse.Namespace:
    config = load_config(args.config)
    for key, value in config.items():
        if hasattr(args, key) and key not in args._cli_keys:
            setattr(args, key, value)
    if args.model_path is None:
        args.model_path = "nyu-visionx/Scale-RAE-Qwen1.5B_DiT2.4B"
    if args.train_jsonl is None:
        raise SystemExit("--train-jsonl is required.")
    if args.output_dir is None:
        args.output_dir = "outputs/loop_lora_gpu"
    args.model_path = expand_path_arg(args.model_path, "model_path")
    args.train_jsonl = expand_path_arg(args.train_jsonl, "train_jsonl")
    args.image_root = expand_path_arg(args.image_root, "image_root")
    args.output_dir = expand_path_arg(args.output_dir, "output_dir")
    return args


def main() -> None:
    args = merge_config(parse_args())
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device_name = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    dtype = resolve_dtype(args.dtype)
    os.environ.setdefault("SCALE_RAE_VISION_DTYPE", dtype_name(dtype))
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer, model, image_processor, _context_len = load_scale_rae_model(
        args.model_path,
        device=str(device),
        dtype=dtype,
        skip_vision_tower_load=args.skip_vision_tower_load,
    )
    model.to(device)
    model.eval()

    lora_config = LoopLoRAConfig(
        loop_start=args.loop_start,
        loop_end=args.loop_end,
        loop_k=args.loop_k,
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        target_attention=True,
        target_mlp=True,
        freeze_non_lora=True,
    )
    wrapped = configure_loop_lora(model, **asdict(lora_config))
    set_lora_train_mode(model)

    trainable_params = [param for param in loop_lora_parameters(model) if param.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable Loop-LoRA parameters found.")

    print(f"Checkpoint loaded into training network: {args.model_path}")
    print(f"Model: {module_device_dtype(model)}")
    if hasattr(model, "diff_head"):
        print(f"Diffusion head: {module_device_dtype(model.diff_head)}")
    print(f"Wrapped {len(wrapped)} Linear modules for Loop-LoRA.")
    print(f"Trainable Loop-LoRA parameters: {sum(p.numel() for p in trainable_params):,}")

    if args.dry_run_load:
        print("dry-run-load complete; optimizer and training loop were not started.")
        return

    dataset = JsonlImagePromptDataset(
        args.train_jsonl,
        image_root=args.image_root,
        prompt_key=args.prompt_key,
        image_key=args.image_key,
        limit=args.limit,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_batch,
        drop_last=True,
    )
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    global_step = 0
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    while global_step < args.max_steps:
        for batch in dataloader:
            set_lora_train_mode(model)
            image_tensor = preprocess_images(batch["image_paths"], image_processor, device=device, dtype=model.dtype)
            z = encode_prompt_latents(model, tokenizer, batch["prompts"], args.assistant_prefix, device=device)
            x = encode_target_features(model, image_tensor).to(device=device, dtype=z.dtype)

            if x.shape[1] != model.diff_head.diffusion_tokens or x.shape[2] != model.diff_head.diffusion_channels:
                raise RuntimeError(
                    "Target feature shape does not match diff_head: "
                    f"x={tuple(x.shape)}, expected tokens={model.diff_head.diffusion_tokens}, "
                    f"channels={model.diff_head.diffusion_channels}"
                )

            loss = model.diff_head.training_loss(z=z, x=x).mean()
            (loss / args.grad_accum_steps).backward()
            running_loss += float(loss.detach().cpu())

            if (global_step + 1) % args.grad_accum_steps == 0:
                if args.max_grad_norm and args.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            global_step += 1
            if global_step % args.log_steps == 0:
                avg = running_loss / args.log_steps
                print(f"step={global_step} loss={avg:.6f}")
                running_loss = 0.0

            if global_step % args.save_steps == 0:
                save_path = os.path.join(args.output_dir, f"checkpoint-step-{global_step}.pt")
                save_loop_lora(model, save_path, lora_config, extra_state={"step": global_step})
                print(f"saved {save_path}")

            if global_step >= args.max_steps:
                break

    final_path = os.path.join(args.output_dir, "checkpoint-final.pt")
    save_loop_lora(model, final_path, lora_config, extra_state={"step": global_step})
    print(f"saved {final_path}")


if __name__ == "__main__":
    main()
