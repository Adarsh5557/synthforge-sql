"""Evaluate a Text-to-SQL model on the held-out benchmark using DuckDB execution accuracy.

Supports:
  - A Hugging Face / local LoRA or full checkpoint (`--model-path ... [--adapter-path ...]`)
  - Comparing predicted SQL output against gold SQL output in DuckDB
  - Saving exact failure logs (used for closed-loop Round 2 data generation!)
"""

import argparse
from pathlib import Path

from src.config import load_yaml
from src.io_utils import save_json
from src.stage0_generate import extract_sql
from src.stage1_heuristics import is_safe_readonly_select
from src.stage5_verify_score import execute_sql
from src.stage6_sample_split import SYSTEM_PROMPT, _format_user_prompt


def evaluate_predictions(examples: list[dict], predictions: list[str]) -> dict:
    """Score predicted SQL strings against gold_sql using exact DuckDB result matching."""
    correct = 0
    valid_sql = 0
    records = []

    for ex, raw_pred in zip(examples, predictions):
        pred_sql = extract_sql(raw_pred)
        gold_res = execute_sql(ex["schema"], ex["gold_sql"])
        safe, ast_reason = is_safe_readonly_select(pred_sql)

        if not safe:
            is_ok = False
            reason = ast_reason
        else:
            pred_res = execute_sql(ex["schema"], pred_sql)
            if pred_res["ok"]:
                valid_sql += 1
            is_ok = pred_res["ok"] and gold_res["ok"] and pred_res["signature"] == gold_res["signature"]
            reason = "ok" if is_ok else ("exec_error: " + pred_res["error"] if not pred_res["ok"] else "wrong_result")

        if is_ok:
            correct += 1

        records.append(
            {
                "id": ex["id"],
                "schema": ex["schema"],
                "difficulty": ex["difficulty"],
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
        "correct": correct,
        "execution_accuracy": round(correct / total, 4) if total else 0.0,
        "valid_sql_rate": round(valid_sql / total, 4) if total else 0.0,
        "failures": [r for r in records if not r["correct"]],
        "records": records,
    }


def _generate_with_hf(model_path: str, adapter_path: str | None, examples: list[dict]) -> list[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, device_map="auto")
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    preds = []
    for ex in examples:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _format_user_prompt(ex["schema"], ex["question"])},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = out[0][inputs["input_ids"].shape[1] :]
        preds.append(tokenizer.decode(new_tokens, skip_special_tokens=True))
    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Text-to-SQL execution accuracy.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--eval-path", default="configs/heldout_eval.yaml")
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    examples = load_yaml(args.eval_path)["examples"]
    preds = _generate_with_hf(args.model_path, args.adapter_path, examples)
    report = evaluate_predictions(examples, preds)
    report["model_path"] = args.model_path
    report["adapter_path"] = args.adapter_path
    save_json(report, Path(args.output_json))
    print(
        f"[Eval] Exec Acc = {report['execution_accuracy']*100:.1f}% "
        f"({report['correct']}/{report['total']}) | "
        f"Valid SQL = {report['valid_sql_rate']*100:.1f}%"
    )


if __name__ == "__main__":
    main()
