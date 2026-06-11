import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LoopLoRAConfig:
    loop_start: int = 8
    loop_end: int = 11
    loop_k: int = 2
    r: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_attention: bool = True
    target_mlp: bool = True
    freeze_non_lora: bool = True


class LoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        r: int = 8,
        alpha: int = 16,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError("LoRA rank r must be positive.")

        self.base = base
        self.r = int(r)
        self.alpha = int(alpha)
        self.scaling = float(alpha) / float(r)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        for param in self.base.parameters():
            param.requires_grad_(False)

        weight = self.base.weight
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=weight.device, dtype=weight.dtype))
        self.lora_B = nn.Parameter(torch.empty((base.out_features, r), device=weight.device, dtype=weight.dtype))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_x = F.linear(self.dropout(x), self.lora_A)
        lora_out = F.linear(lora_x, self.lora_B)
        return base_out + lora_out * self.scaling


def _unwrap_module(model: nn.Module) -> nn.Module:
    for attr in ("module", "base_model"):
        if hasattr(model, attr):
            candidate = getattr(model, attr)
            if isinstance(candidate, nn.Module):
                return _unwrap_module(candidate)
    return model


def find_dit_model(model: nn.Module) -> nn.Module:
    root = _unwrap_module(model)

    diff_head = getattr(root, "diff_head", None)
    if diff_head is not None:
        dit = getattr(diff_head, "model", None)
        if isinstance(dit, nn.Module) and hasattr(dit, "dit_blocks"):
            return dit

    if hasattr(root, "model") and isinstance(root.model, nn.Module) and hasattr(root.model, "dit_blocks"):
        return root.model

    if hasattr(root, "dit_blocks"):
        return root

    raise ValueError("Could not find a diffusion DiT module with `dit_blocks`.")


def _set_submodule(root: nn.Module, path: str, module: nn.Module) -> None:
    if "." in path:
        parent_path, leaf_name = path.rsplit(".", 1)
        parent = root.get_submodule(parent_path)
    else:
        parent = root
        leaf_name = path

    if isinstance(parent, (nn.ModuleList, nn.Sequential)) and leaf_name.isdigit():
        parent[int(leaf_name)] = module
    else:
        setattr(parent, leaf_name, module)


def _linear_paths(prefix: str, module: nn.Module) -> Iterable[Tuple[str, nn.Linear]]:
    for name, child in module.named_modules():
        if not name:
            continue
        if isinstance(child, LoRALinear):
            continue
        if isinstance(child, nn.Linear):
            yield f"{prefix}.{name}", child


def _mark_only_lora_trainable(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.lora_A.requires_grad_(True)
            module.lora_B.requires_grad_(True)


def configure_loop_lora(
    model: nn.Module,
    loop_start: int = 8,
    loop_end: int = 11,
    loop_k: int = 2,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
    target_attention: bool = True,
    target_mlp: bool = True,
    freeze_non_lora: bool = True,
) -> List[str]:
    dit = find_dit_model(model)
    blocks = getattr(dit, "dit_blocks")

    if loop_start < 0 or loop_end < loop_start:
        raise ValueError(f"Invalid loop range: {loop_start}..{loop_end}")
    if loop_end >= len(blocks):
        raise ValueError(f"Loop end {loop_end} exceeds DiT depth {len(blocks)}.")
    if not target_attention and not target_mlp:
        raise ValueError("At least one LoRA target group must be enabled.")

    if freeze_non_lora:
        for param in model.parameters():
            param.requires_grad_(False)

    wrapped: List[str] = []
    for block_idx in range(loop_start, loop_end + 1):
        block = blocks[block_idx]
        candidates: List[Tuple[str, nn.Linear]] = []
        if target_attention and hasattr(block, "attn"):
            candidates.extend(_linear_paths(f"dit_blocks.{block_idx}.attn", block.attn))
        if target_mlp and hasattr(block, "mlp"):
            candidates.extend(_linear_paths(f"dit_blocks.{block_idx}.mlp", block.mlp))

        for path, linear in candidates:
            if ".adaLN_modulation." in path or path.startswith("final_layer."):
                continue
            _set_submodule(dit, path, LoRALinear(linear, r=r, alpha=alpha, dropout=dropout))
            wrapped.append(path)

    dit.loop_lora_enabled = bool(loop_k > 1)
    dit.loop_lora_start = int(loop_start)
    dit.loop_lora_end = int(loop_end)
    dit.loop_lora_k = int(loop_k)

    if freeze_non_lora:
        _mark_only_lora_trainable(model)

    if not wrapped:
        raise ValueError("No Linear modules were wrapped for Loop-LoRA.")

    return wrapped


def loop_lora_parameters(model: nn.Module) -> Iterable[nn.Parameter]:
    for module in model.modules():
        if isinstance(module, LoRALinear):
            yield module.lora_A
            yield module.lora_B


def get_loop_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if ".lora_A" in name or ".lora_B" in name
    }


def save_loop_lora(
    model: nn.Module,
    output_path: str,
    config: LoopLoRAConfig,
    extra_state: Optional[Dict] = None,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    payload = {
        "format": "scale_rae_loop_lora",
        "config": asdict(config),
        "state_dict": get_loop_lora_state_dict(model),
        "extra_state": extra_state or {},
    }
    torch.save(payload, output_path)


def load_loop_lora(
    model: nn.Module,
    checkpoint_path: str,
    map_location: str = "cpu",
    strict: bool = True,
    override_loop_k: Optional[int] = None,
) -> LoopLoRAConfig:
    payload = torch.load(checkpoint_path, map_location=map_location)
    if isinstance(payload, dict) and "state_dict" in payload:
        cfg_dict = dict(payload.get("config", {}))
        state_dict = payload["state_dict"]
    elif isinstance(payload, dict):
        cfg_dict = {}
        state_dict = payload
    else:
        raise ValueError(f"Unsupported Loop-LoRA checkpoint format: {checkpoint_path}")

    cfg = LoopLoRAConfig(**{**asdict(LoopLoRAConfig()), **cfg_dict})
    if override_loop_k is not None:
        cfg.loop_k = int(override_loop_k)

    configure_loop_lora(
        model,
        loop_start=cfg.loop_start,
        loop_end=cfg.loop_end,
        loop_k=cfg.loop_k,
        r=cfg.r,
        alpha=cfg.alpha,
        dropout=cfg.dropout,
        target_attention=cfg.target_attention,
        target_mlp=cfg.target_mlp,
        freeze_non_lora=cfg.freeze_non_lora,
    )
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    unexpected = [key for key in unexpected if ".lora_" in key]
    missing_lora = [key for key in missing if ".lora_" in key]
    if strict and (missing_lora or unexpected):
        raise RuntimeError(
            "Loop-LoRA checkpoint mismatch: "
            f"missing={missing_lora[:8]}, unexpected={unexpected[:8]}"
        )
    return cfg


def write_loop_lora_config(config: LoopLoRAConfig, output_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(asdict(config), f, indent=2)
