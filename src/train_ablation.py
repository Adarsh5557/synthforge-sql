"""Minimal LoRA SFT script for the Raw vs Curated data ablation (GPU / HF Jobs / Colab).

Trains a small open model (e.g., Qwen/Qwen2.5-1.5B-Instruct) on either:
  - 01_raw_sft_baseline.jsonl   (Baseline B: uncurated raw synthetic data)
  - 07_curated_sft_train.jsonl  (Ours: curated, verified, deduplicated data)

Prompt tokens are masked to -100 so loss is computed ONLY on the assistant's SQL answer.
Rows whose prompt alone exceeds `max_len - 16` are skipped to prevent all-(-100) NaN losses.
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


def load_jsonl_subset(path: str, max_samples: int | None, seed: int) -> list[dict]:
    """Read JSONL rows and optionally take a reproducible shuffled subset."""
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if max_samples is not None and len(rows) > max_samples:
        rng = random.Random(seed)
        rows = list(rows)
        rng.shuffle(rows)
        rows = rows[:max_samples]
    return rows


class ChatSFTDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_len: int = 1536) -> None:
        self.items = []
        self.skipped_too_long = 0
        for row in rows:
            msgs = row["messages"]
            prompt_text = tokenizer.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=True
            )
            full_text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(
                full_text, add_special_tokens=False, truncation=True, max_length=max_len
            )["input_ids"]

            # Ensure at least 16 assistant target tokens remain unmasked.
            if len(prompt_ids) >= len(full_ids) - 4 or len(prompt_ids) >= max_len - 16:
                self.skipped_too_long += 1
                continue

            labels = list(full_ids)
            for i in range(len(prompt_ids)):
                labels[i] = -100
            self.items.append((full_ids, labels))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA SFT ablation trainer.")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-len", type=int, default=1536)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    rows = load_jsonl_subset(args.train_jsonl, args.max_samples, args.seed)
    dataset = ChatSFTDataset(rows, tokenizer, max_len=args.max_len)
    if len(dataset) == 0:
        raise ValueError(f"No usable training examples found in {args.train_jsonl}")
    print(
        f"[Train] {args.train_jsonl} -> {len(dataset)} usable rows "
        f"(skipped_too_long={dataset.skipped_too_long}, requested_max={args.max_samples})",
        flush=True,
    )

    def collate(batch):
        max_l = max(len(x[0]) for x in batch)
        input_ids, attn, labels = [], [], []
        for ids, labs in batch:
            pad = max_l - len(ids)
            input_ids.append(ids + [pad_id] * pad)
            attn.append([1] * len(ids) + [0] * pad)
            labels.append(labs + [-100] * pad)
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(attn, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=dtype, device_map="auto")
    # Gradient checkpointing cuts peak activation VRAM dramatically (especially with Qwen's 152k vocab).
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = max(1, (len(loader) + args.grad_accum - 1) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)

    t0 = time.monotonic()
    epoch_losses = []
    for epoch in range(1, args.epochs + 1):
        losses = []
        optimizer.zero_grad()
        for step_idx, (input_ids, attn, labels) in enumerate(loader, 1):
            input_ids = input_ids.to(model.device)
            attn = attn.to(model.device)
            labels = labels.to(model.device)
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            (out.loss / args.grad_accum).backward()
            losses.append(float(out.loss.item()))

            if step_idx % args.grad_accum == 0 or step_idx == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        avg_loss = round(sum(losses) / len(losses), 4)
        epoch_losses.append(avg_loss)
        print(f"  Epoch {epoch}/{args.epochs} | avg_loss={avg_loss:.4f} | elapsed={time.monotonic()-t0:.1f}s", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    metrics = {
        "model_name": args.model_name,
        "train_jsonl": args.train_jsonl,
        "usable_samples": len(dataset),
        "skipped_too_long": dataset.skipped_too_long,
        "epochs": args.epochs,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "lr": args.lr,
        "epoch_losses": epoch_losses,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    (out_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[Saved] LoRA adapter -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
