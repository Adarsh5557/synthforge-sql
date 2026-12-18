"""Evaluate a Text-to-SQL model using DuckDB (built-in) or SQLite (Spider) execution accuracy.

Uses length-sorted, left-padded batched generation for fast evaluation on 1,034 Spider Dev
queries, and saves exact failure logs for closed-loop Round 2 data generation.
"""

import argparse
import time
from pathlib import Path

from src.config import load_yaml
from src.io_utils import save_json
from src.stage0_generate import extract_sql
from src.stage1_heuristics import is_safe_readonly_select
from src.stage5_verify_score import execute_sql
from src.stage6_sample_split import _format_user_prompt, get_system_prompt


def evaluate_predictions(
    examples: list[dict],
    predictions: list[str],
    dialect: str = "duckdb",
) -> dict:
    """Score predicted SQL strings against gold_sql using normalized execution matching."""
    correct = 0
    valid_sql = 0
    gold_ok_count = 0
    records = []

    for ex, raw_pred in zip(examples, predictions):
        pred_sql = extract_sql(raw_pred)
        gold_res = execute_sql(ex["schema"], ex["gold_sql"], dialect=dialect, timeout_seconds=5.0, max_rows=50_000)
        if gold_res["ok"]:
            gold_ok_count += 1

        try:
            safe, ast_reason = is_safe_readonly_select(pred_sql, dialect=dialect)
        except Exception as exc:
            safe, ast_reason = False, f"parse_error: {str(exc)[:120]}"
        if not safe:
            is_ok = False
            reason = ast_reason
        else:
            pred_res = execute_sql(ex["schema"], pred_sql, dialect=dialect, timeout_seconds=5.0, max_rows=50_000)
            if pred_res["ok"]:
                valid_sql += 1
            is_ok = pred_res["ok"] and gold_res["ok"] and pred_res["signature"] == gold_res["signature"]
            if is_ok:
                reason = "ok"
            elif not pred_res["ok"]:
                reason = "exec_error: " + pred_res["error"]
            elif not gold_res["ok"]:
                reason = "gold_exec_error"
            else:
                reason = "wrong_result"

        if is_ok:
            correct += 1

        records.append(
            {
                "id": ex["id"],
                "schema": ex["schema"],
                "difficulty": ex.get("difficulty", ""),
                "question": ex["question"],
                "gold_sql": ex["gold_sql"],
                "pred_sql": pred_sql,
                "correct": is_ok,
                "reason": reason,
            }
        )

    total = len(examples)
    return {
        "total": total,
        "gold_exec_ok": gold_ok_count,
        "correct": correct,
        "execution_accuracy": round(correct / total, 4) if total else 0.0,
        "valid_sql_rate": round(valid_sql / total, 4) if total else 0.0,
        "failures": [r for r in records if not r["correct"]],
        "records": records,
    }


def _generate_with_hf(
    model_path: str,
    adapter_path: str | None,
    examples: list[dict],
    dialect: str = "duckdb",
    batch_size: int = 32,
    max_new_tokens: int = 200,
) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = "left"  # required for batched decoder-only generation
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, device_map="auto")
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path).merge_and_unload()
    model.eval()

    sys_prompt = get_system_prompt(dialect)
    prompts = []
    for ex in examples:
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": _format_user_prompt(ex["schema"], ex["question"])},
        ]
        prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    # Sort by prompt length so each batch has minimal padding waste; restore original order later.
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    preds = [""] * len(prompts)

    # Clear sampling fields on generation_config so do_sample=False stays clean.
    if hasattr(model, "generation_config"):
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None

    t0 = time.monotonic()
    total_batches = (len(order) + batch_size - 1) // batch_size
    for b_idx, start in enumerate(range(0, len(order), batch_size), 1):
        idxs = order[start : start + batch_size]
        batch_prompts = [prompts[i] for i in idxs]
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=3584,
        ).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        for row_idx, seq in zip(idxs, out):
            preds[row_idx] = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)

        if b_idx % 5 == 0 or b_idx == total_batches:
            print(
                f"  [Eval Gen] batch {b_idx}/{total_batches} "
                f"({min(start + batch_size, len(order))}/{len(order)}) "
                f"elapsed={time.monotonic() - t0:.1f}s",
                flush=True,
            )
    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Text-to-SQL execution accuracy.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--eval-path", default="configs/heldout_eval.yaml")
    parser.add_argument("--spider-dir", default=None, help="Evaluate on official Spider dev (1,034 queries)")
    parser.add_argument("--dialect", choices=["duckdb", "sqlite"], default="duckdb")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    dialect = "sqlite" if args.spider_dir else args.dialect
    if args.spider_dir:
        from src.spider_data import load_spider_splits

        _, examples = load_spider_splits(args.spider_dir)
        benchmark = "spider_dev"
    else:
        examples = load_yaml(args.eval_path)["examples"]
        benchmark = Path(args.eval_path).stem

    if args.limit is not None:
        examples = examples[: args.limit]

    print(
        f"[Eval:{benchmark}] n={len(examples)} | model={args.model_path} "
        f"| adapter={args.adapter_path} | dialect={dialect}",
        flush=True,
    )
    preds = _generate_with_hf(
        args.model_path,
        args.adapter_path,
        examples,
        dialect=dialect,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
    out_path = Path(args.output_json)
    save_json({"predictions": preds}, out_path.with_suffix(".preds.json"))
    report = evaluate_predictions(examples, preds, dialect=dialect)
    report["benchmark"] = benchmark
    report["dialect"] = dialect
    report["model_path"] = args.model_path
    report["adapter_path"] = args.adapter_path
    save_json(report, out_path)
    print(
        f"[Eval:{benchmark}] Exec Acc = {report['execution_accuracy']*100:.2f}% "
        f"({report['correct']}/{report['total']}, gold_ok={report['gold_exec_ok']}) | "
        f"Valid SQL = {report['valid_sql_rate']*100:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
