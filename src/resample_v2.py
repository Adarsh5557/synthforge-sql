"""Round 2 closed-loop resampling: rebuild Stage 6 with complexity-stratified selection.

Reuses the already-verified `06_verified_scored.parquet` and the training-seed ratios from
`00_seeds.parquet` (zero LLM regeneration, zero peeking at held-out dev eval!).
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from src.config import DedupConfig, SamplingConfig
from src.io_utils import load_parquet, save_jsonl, save_parquet
from src.schemas import register_sqlite_dir
from src.stage5_verify_score import score_sql_complexity
from src.stage6_sample_split import _complexity_bucket, run_stage6


def _extract_ddls_from_raw_jsonl(raw_jsonl: Path) -> dict[str, str]:
    """Recover each schema's CREATE TABLE DDL from 01_raw_sft_baseline.jsonl."""
    ddls: dict[str, str] = {}
    with raw_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            schema = row["schema"]
            if schema in ddls:
                continue
            user_msg = row["messages"][1]["content"]
            prefix = "Schema:\n"
            marker = "\n\nQuestion:"
            if user_msg.startswith(prefix) and marker in user_msg:
                ddls[schema] = user_msg[len(prefix) : user_msg.index(marker)]
    return ddls


def main() -> None:
    parser = argparse.ArgumentParser(description="Resample verified Stage 5 data using stratified Stage 6.")
    parser.add_argument("--run-dir", default="artifacts/runs/spider_v1")
    parser.add_argument("--dialect", choices=["duckdb", "sqlite"], default="sqlite")
    parser.add_argument("--target-sft-size", type=int, default=1112)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--diversity-max-cosine", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if args.dialect == "sqlite":
        ddls = _extract_ddls_from_raw_jsonl(run_dir / "01_raw_sft_baseline.jsonl")
        register_sqlite_dir(run_dir, ddls)

    # Compute Easy / Medium / Hard target ratios strictly from the TRAINING seeds.
    seeds = load_parquet(run_dir / "00_seeds.parquet")
    seed_buckets = Counter(
        _complexity_bucket(score_sql_complexity(s["gold_sql"], dialect=args.dialect))
        for s in seeds
    )
    total_seeds = sum(seed_buckets.values()) or 1
    ratios = {b: round(seed_buckets.get(b, 0) / total_seeds, 4) for b in ("easy", "medium", "hard")}
    print(f"[Resample v2] Train-seed ratios (n={total_seeds}): {ratios}")

    annotated = load_parquet(run_dir / "06_verified_scored.parquet")
    cfg = SamplingConfig(
        target_sft_size=args.target_sft_size,
        selection_strategy="stratified",
        diversity_max_cosine=args.diversity_max_cosine,
        val_ratio=args.val_ratio,
    )
    # Stage 3 already ran dense SemDeDup (bge-small-en-v1.5); TF-IDF handles fast tie-level diversity here.
    splits, metrics = run_stage6(
        annotated, cfg, DedupConfig(embedding_backend="tfidf"),
        seed=args.seed, dialect=args.dialect, bucket_ratios=ratios,
    )

    save_parquet(splits["sft_train"], run_dir / "07_curated_sft_v2_train.parquet")
    save_parquet(splits["sft_val"], run_dir / "07_curated_sft_v2_val.parquet")
    save_jsonl(splits["sft_train"], run_dir / "07_curated_sft_v2_train.jsonl")
    save_jsonl(splits["sft_val"], run_dir / "07_curated_sft_v2_val.jsonl")

    tr = splits["sft_train"]
    b_cnt = Counter(_complexity_bucket(r["complexity_score"]) for r in tr)
    joins = sum("JOIN" in r["sql"].upper() for r in tr)
    lens = sorted(len(r["sql"]) for r in tr)
    p50 = lens[len(lens) // 2] if lens else 0
    print(f"[Resample v2] Metrics: {metrics}")
    print(
        f"[Resample v2] Train (n={len(tr)}): buckets={dict(b_cnt)} | "
        f"JOIN={100*joins/max(len(tr),1):.1f}% | p50_len={p50} | "
        f"schemas={len({r['schema'] for r in tr})}"
    )


if __name__ == "__main__":
    main()
