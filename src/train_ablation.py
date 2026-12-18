"""Minimal LoRA SFT script for the Raw vs Curated data ablation (GPU / HF Jobs / Colab).

Trains a small open model (e.g., Qwen/Qwen2.5-Coder-1.5B-Instruct) on either:
  - 01_raw_sft_baseline.jsonl   (Baseline B: uncurated raw synthetic data)
  - 07_curated_sft_train.jsonl  (Ours: curated, verified, deduplicated data)

Prompt tokens are masked to -100 so loss is computed ONLY on the assistant's SQL answer.
"""

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


class ChatSFTDataset(Dataset):
    def __init__(self, jsonl_path: str, tokenizer, max_len: int = 1024) -> None:
        self.items = []
        with Path(jsonl_path).open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                msgs = row["messages"]
                prompt_text = tokenizer.apply_chat_template(
                    msgs[:-1], tokenize=False, add_generation_prompt=True
                )
                full_text = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False
                )
                prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
                full_ids = tokenizer(full_text, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]

                # Mask prompt tokens with -100 so cross-entropy ignores them.
                labels = list(full_ids)
                for i in range(min(len(prompt_ids), len(labels))):
                    labels[i] = -100
                self.items.append((full_ids, labels))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA SFT ablation trainer.")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=16)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    dataset = ChatSFTDataset(args.train_jsonl, tokenizer, max_len=args.max_len)
    if len(dataset) == 0:
        raise ValueError(f"No training examples found in {args.train_jsonl}")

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
    model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=dtype, device_map="auto")
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = max(1, len(loader) * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)

    for epoch in range(1, args.epochs + 1):
        losses = []
        for input_ids, attn, labels in loader:
            input_ids = input_ids.to(model.device)
            attn = attn.to(model.device)
            labels = labels.to(model.device)
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            losses.append(float(out.loss.item()))
        print(f"Epoch {epoch}/{args.epochs} | avg_loss={sum(losses)/len(losses):.4f}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"[Saved] LoRA adapter -> {out_dir}")


if __name__ == "__main__":
    main()
