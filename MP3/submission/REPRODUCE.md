# Reproduction Instructions (Offline Linux, 4 CPU Threads)

## 1. Environment Setup

Extract the official `MP3_SQL_student_package.zip` and place this `submission/` folder inside the top-level directory (`MP3_SQL_student_package/submission/`). Place the two LoRA adapter files (`adapter_model.safetensors`, `adapter_config.json`) from the separate `adapter.zip` into a local directory, e.g. `./adapter_export/`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-model.txt
python -m mp3_sql.check_data
```

## 2. Provision Declared Public Base Model (Before Offline Execution)

Base model: `Qwen/Qwen3-0.6B`, immutable revision `c1899de289a04d12100db370d81485cdf75e47ca` (596,049,920 base parameters + 20,185,088 LoRA A/B parameters = **616,235,008** actual parameters total, strictly under the 1,000,000,000 limit).

```bash
python -c '
from huggingface_hub import snapshot_download
snapshot_download(
    "Qwen/Qwen3-0.6B",
    revision="c1899de289a04d12100db370d81485cdf75e47ca",
    local_dir="./qwen3_06b",
)
'
```

## 3. Exact Offline CPU Reproduction Commands

The agent loads the base model and LoRA adapter **locally and offline** (`local_files_only=True, trust_remote_code=False, use_safetensors=True`, `PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)`) once per process and reuses them across tasks (`--workers 1`). `submission/submission.py` automatically adds its own directory to `sys.path`, so no `PYTHONPATH` override is required.

### Validation Split (120 tasks)
```bash
CUDA_VISIBLE_DEVICES="" \
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
MP3_BASE_MODEL="$PWD/qwen3_06b" \
MP3_ADAPTER_DIR="$PWD/adapter_export" \
MP3_FORCE_CPU=1 \
MP3_CPU_THREADS=4 \
OMP_NUM_THREADS=4 \
MKL_NUM_THREADS=4 \
OPENBLAS_NUM_THREADS=4 \
MP3_LLM_LOG="$PWD/outputs/llm_usage_validation.jsonl" \
python -m mp3_sql.predict \
  --split validation \
  --workers 1 \
  --method submission/submission.py \
  --checkpoint submission/config.json \
  --output outputs/validation.json

python -m mp3_sql.score \
  --split validation \
  --predictions outputs/validation.json \
  --output outputs/validation-score.json
```

### Official Test Split (240 tasks)
```bash
CUDA_VISIBLE_DEVICES="" \
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
MP3_BASE_MODEL="$PWD/qwen3_06b" \
MP3_ADAPTER_DIR="$PWD/adapter_export" \
MP3_FORCE_CPU=1 \
MP3_CPU_THREADS=4 \
OMP_NUM_THREADS=4 \
MKL_NUM_THREADS=4 \
OPENBLAS_NUM_THREADS=4 \
MP3_LLM_LOG="$PWD/outputs/llm_usage_test.jsonl" \
python -m mp3_sql.predict \
  --split test \
  --workers 1 \
  --method submission/submission.py \
  --checkpoint submission/config.json \
  --output outputs/test.json

python -m mp3_sql.score \
  --split test \
  --predictions outputs/test.json \
  --output outputs/test-score.json
```

### Ablation Flags
- **Pure-CPU deterministic harness (no live LLM)**: set `MP3_USE_LIVE_LLM=0`.
- **Disable 1-token `VERIFY_SQL` critic**: set `MP3_USE_VERIFY_CRITIC=0`.

## 4. Measured Offline Linux CPU Performance (4 Threads)

Recorded in `outputs/cpu_repro_stats.json`:
- **Validation (120 tasks)**: **111 / 120 = 92.50%**, prediction `480.8s`, scoring `6.8s`, mean tool calls `5.16`, peak RSS `4,898.2 MiB` (`4.78 GiB`).
- **Test (240 tasks)**: **206 / 240 = 85.83%**, prediction `803.0s` (~13.4 min, well within the 2-hour limit), scoring `13.6s` (within 180s), mean tool calls `4.98`, peak RSS `4,902.3 MiB` (`4.79 GiB`, well within 16 GiB).
- **LLM budget compliance on Test**: `407` total calls across `182/240` tasks (`307` 1-token `VERIFY_SQL` passes + `100` SQL generations; max `6` calls on any single task `<= 6`; max `117` new tokens `<= 2,048`).

## 5. Training Reproduction (Strictly Train Split & Train Databases Only)

```bash
# Stage 1: Synthesize and execution-verify additional tasks strictly on the 118 train databases
PYTHONPATH="$PWD:$PWD/submission" python training/synth_train_dbs.py \
  --out training/synth_train_tasks.jsonl \
  --per-db 24

# Stage 2: Build unified 10,529-example multi-task SFT v4 dataset (generation + feedback repair + VERIFY_SQL critic)
PYTHONPATH="$PWD:$PWD/submission" python training/build_mega_sft_v4.py \
  --synth training/synth_train_tasks.jsonl \
  --out training/sft_mega_v4.jsonl \
  --prov training/data_provenance_v4.json

# Stage 3: Train Qwen3-0.6B LoRA v4 (r=32, alpha=64, 3 epochs on NVIDIA A40)
python training/train_lora.py \
  --data training/sft_mega_v4.jsonl \
  --output-dir ./lora_v4_out \
  --model-dir ./qwen3_06b \
  --epochs 3 --batch-size 4 --grad-accum 4 --grad-ckpt --lr 1.5e-4 \
  --lora-r 32 --lora-alpha 64 --lora-dropout 0.05 --max-len 1536 --seed 7506
# Select Epoch 3 checkpoint (lora_v4_out/adapter_ep3).
```
