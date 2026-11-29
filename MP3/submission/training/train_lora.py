"""Train compliant Qwen/Qwen3-0.6B LoRA adapter (LoRA A/B matrices only) on train-only SFT data.
Strict compliance with DASE7506 MP3 rules:
  - Base model: Qwen/Qwen3-0.6B, revision c1899de289a04d12100db370d81485cdf75e47ca
  - Train ONLY LoRA A/B matrices (no embeddings, lm_head, biases, modules_to_save)
  - Export ONLY adapter_model.safetensors and adapter_config.json
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, TaskType, get_peft_model

BASE_REPO = "Qwen/Qwen3-0.6B"
BASE_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


class ChatSFTDataset(Dataset):
    def __init__(self, rows, tokenizer, max_len=1536):
        self.samples = []
        skipped = 0
        for r in rows:
            msgs = r["messages"]
            prompt_msgs = msgs[:-1]
            prompt_text = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            full_text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
            p_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            f_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
            if len(f_ids) > max_len or len(p_ids) >= len(f_ids):
                skipped += 1
                continue
            labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
            self.samples.append((f_ids, labels))
        print(f"Loaded {len(self.samples)} tokenized SFT samples (skipped {skipped} > {max_len} tokens)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def make_collate(pad_id):
    def collate(batch):
        max_l = max(len(x[0]) for x in batch)
        input_ids, attn_mask, labels = [], [], []
        for ids, labs in batch:
            pad = max_l - len(ids)
            input_ids.append(ids + [pad_id] * pad)
            attn_mask.append([1] * len(ids) + [0] * pad)
            labels.append(labs + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
    return collate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=str, default=BASE_REPO)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--max-len", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=7506)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    t0 = time.time()
    is_local = Path(args.model_dir).is_dir()
    load_kwargs = {"trust_remote_code": False}
    if is_local:
        load_kwargs["local_files_only"] = True
    else:
        load_kwargs["revision"] = BASE_REVISION

    print(f"Loading tokenizer & base model from {args.model_dir} (rev={BASE_REVISION})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, **load_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=dtype,
        use_safetensors=True,
        **load_kwargs,
    )
    model.config.use_cache = False
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    # Strict MP3 rule: ONLY LoRA A/B matrices, no bias, no modules_to_save, no embeddings/lm_head
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        modules_to_save=None,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Double-check compliance: every trainable parameter must be lora_A or lora_B
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    bad = [n for n in trainable_names if ("lora_A" not in n and "lora_B" not in n)]
    assert not bad, f"Non-LoRA trainable params detected: {bad[:5]}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    ds = ChatSFTDataset(rows, tokenizer, max_len=args.max_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=make_collate(tokenizer.pad_token_id))

    total_steps = math.ceil(len(loader) / args.grad_accum) * args.epochs
    warmup_steps = max(1, int(0.06 * total_steps))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    model.train()
    log_entries = []
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        running_loss = 0.0
        n_batches = 0
        optimizer.zero_grad()
        for step, batch in enumerate(loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / args.grad_accum
            loss.backward()
            running_loss += out.loss.item()
            n_batches += 1

            if step % args.grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                if global_step % 20 == 0 or step == len(loader):
                    avg_l = running_loss / max(n_batches, 1)
                    lr_now = scheduler.get_last_lr()[0]
                    rec = {"epoch": epoch, "step": global_step, "loss": round(avg_l, 4), "lr": round(lr_now, 7)}
                    log_entries.append(rec)
                    print(f"Epoch {epoch}/{args.epochs} step {global_step}/{total_steps} loss={avg_l:.4f} lr={lr_now:.2e}", flush=True)

        # Save per-epoch adapter snapshot for validation epoch selection
        if epoch >= 1:
            ep_dir = args.output_dir / f"adapter_ep{epoch}"
            model.save_pretrained(ep_dir, safe_serialization=True)
            for p in list(ep_dir.iterdir()):
                if p.name not in ("adapter_model.safetensors", "adapter_config.json"):
                    p.unlink()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = args.output_dir / "adapter"
    model.save_pretrained(adapter_dir, safe_serialization=True)

    # Keep strictly ONLY adapter_model.safetensors and adapter_config.json in adapter_dir
    for p in list(adapter_dir.iterdir()):
        if p.name not in ("adapter_model.safetensors", "adapter_config.json"):
            p.unlink()

    elapsed = time.time() - t0
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    summary = {
        "base_repo": BASE_REPO,
        "base_revision": BASE_REVISION,
        "total_parameters_with_adapter": total_params,
        "trainable_lora_parameters": trainable_params,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": lora_cfg.target_modules if isinstance(lora_cfg.target_modules, list) else sorted(lora_cfg.target_modules),
        "epochs": args.epochs,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "lr": args.lr,
        "max_len": args.max_len,
        "seed": args.seed,
        "train_samples": len(ds),
        "wall_seconds": round(elapsed, 2),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "log": log_entries,
    }
    (args.output_dir / "training_record.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("DONE! Adapter saved to:", adapter_dir)
    print(json.dumps({k: v for k, v in summary.items() if k != "log"}, indent=2))


if __name__ == "__main__":
    main()
