# Evaluation Wrappers

This directory keeps Scale-RAE inference connected to GenEval and DPG-Bench without vendoring their full repositories.

## Generate benchmark images

```bash
python eval/generate_for_benchmark.py \
  --benchmark geneval \
  --metadata-file /path/to/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir outputs/geneval_a0 \
  --model-path nyu-visionx/Scale-RAE-Qwen1.5B_DiT2.4B \
  --num-images-per-prompt 4
```

For a Loop-LoRA B2 checkpoint:

```bash
python eval/generate_for_benchmark.py \
  --benchmark geneval \
  --metadata-file /path/to/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir outputs/geneval_b2 \
  --loop-lora-path outputs/loop_lora_b2/checkpoint-final.pt \
  --num-images-per-prompt 4
```

Use `--benchmark dpg` with a DPG prompt JSONL/text-converted JSONL. The script writes decoded images and `metadata.jsonl` in the output directory.

## Run official evaluation

Clone or place the official benchmark repos locally, then call:

```bash
python eval/run_eval.py \
  --benchmark geneval \
  --repo /path/to/geneval \
  --image-dir outputs/geneval_b2 \
  --output-json outputs/geneval_b2/results.json
```

```bash
python eval/run_eval.py \
  --benchmark dpg \
  --repo /path/to/ELLA \
  --image-dir outputs/dpg_b2 \
  --resolution 512
```

If your local benchmark checkout uses a different command, pass `--command-template`.

## Environment check

```bash
python eval/check_eval_env.py
```

On the current Windows setup, DPG-Bench entry points are importable and the wrapper dry-run works. Full DPG scoring will download the ModelScope mPLUG VQA model the first time it is executed.

GenEval generation and wrapper dry-run work, but official GenEval scoring requires OpenMMLab `mmcv` with native `mmcv._ext` ops plus the Mask2Former checkpoint. Native Windows did not have a matching prebuilt `mmcv` wheel for this Torch/CUDA pair, and source build requires Microsoft C++ Build Tools. Use WSL/Linux or install the C++ build tools before running official GenEval scoring.
