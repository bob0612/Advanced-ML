# DASE7506 MP3: Hybrid Execution-Feedback SQL Repair Agent (`v4.1` + LoRA v4)

## Official Offline Linux 4-Thread CPU Results
- **Validation (120 tasks)**: **111 / 120 = 92.50%** (`480.8s` pred, `6.8s` score, `4.78 GiB` peak RSS, `5.16` mean tool calls)
- **Test (240 tasks, all 3 grading DB instances)**: **206 / 240 = 85.83%** (`803.0s` pred, `13.6s` score, `4.79 GiB` peak RSS, `4.98` mean tool calls)

## Artifacts
- **Source export ZIP** (`<= 16 MiB`): `MP3/submission_source.zip` (0.34 MiB)
- **LoRA adapter ZIP** (`<= 512 MiB`, exact 2 files: `adapter_model.safetensors`, `adapter_config.json`): `MP3/adapter.zip` (71.18 MiB)
- **Official test-score JSON**: `MP3/outputs/test-score.json`
- **Report & Reproduction**: `MP3/submission/report.md`, `MP3/submission/REPRODUCE.md`

## Model & Compliance Summary
- **Base model**: `Qwen/Qwen3-0.6B`, immutable revision `c1899de289a04d12100db370d81485cdf75e47ca` (`596,049,920` parameters)
- **Adapter**: Pure LoRA A/B (`r=32`, `lora_alpha=64`, `bias="none"`, `modules_to_save=null`), `20,185,088` trainable parameters -> **`616,235,008`** actual parameters total (`<= 1B`)
- **LLM budget on Test**: `407` calls across `182/240` tasks (`307` 1-token `VERIFY_SQL` passes + `100` SQL generations; max `6` calls/task `<= 6`; max `117` new tokens `<= 2,048`)
- **Data provenance**: Strictly train split (480 train tasks + 2,312 execution-verified synthetic tasks generated offline over the 118 train databases only; `validation_or_test_used: false`).
