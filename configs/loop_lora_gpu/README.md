# Loop-LoRA GPU Configs

The portable configs avoid machine-specific drive letters. Set these
environment variables before launching training:

PowerShell:

```powershell
$env:SCALE_RAE_MODEL_PATH = "checkpoints/Scale-RAE-Qwen1.5B_DiT2.4B"
$env:SCALE_RAE_DATA_ROOT = "D:/Scale-RAE-data"
$env:SCALE_RAE_OUTPUT_ROOT = "outputs/loop_lora_gpu"
$env:HF_HOME = ".hf_cache"
$env:TRANSFORMERS_CACHE = ".hf_cache/transformers"
```

Bash:

```bash
export SCALE_RAE_MODEL_PATH=checkpoints/Scale-RAE-Qwen1.5B_DiT2.4B
export SCALE_RAE_DATA_ROOT=/data/Scale-RAE-data
export SCALE_RAE_OUTPUT_ROOT=outputs/loop_lora_gpu
export HF_HOME=.hf_cache
export TRANSFORMERS_CACHE=.hf_cache/transformers
```

Expected data layout:

```text
$SCALE_RAE_DATA_ROOT/
  images/
  subsets/
    stage1_blip_flux_180198.jsonl
    blip3o_web_110325.jsonl
    flux_synthetic_69873.jsonl
```

Smoke test:

```bash
python scale_rae/train/train_loop_lora_gpu.py \
  --config configs/loop_lora_gpu/b2_smoke_2samples_portable.json
```

Main BLIP+FLUX run:

```bash
python scale_rae/train/train_loop_lora_gpu.py \
  --config configs/loop_lora_gpu/b2_blip_flux_180k_portable.json
```
