"""Single CLI entrypoint that runs Stage 0 -> Stage 6 -> Report.

Example (free offline smoke test):
    python -m src.run_pipeline --config configs/pipeline.yaml

Example (real teacher on a local/HF Jobs vLLM server):
    python -m src.run_pipeline --config configs/pipeline.yaml \
        --run-name real_v1 --backend openai_compatible \
        --base-url http://localhost:8000/v1 \
        --num-prompts 500 --embedding-backend sentence-transformers
"""

import argparse
from pathlib import Path

from src.config import load_config, load_yaml
from src.io_utils import save_jsonl, save_parquet
from src.llm_client import LLMClient
from src.report import write_reports
from src.stage0_generate import run_stage0
from src.stage1_heuristics import run_stage1
from src.stage2_pii_safety import run_stage2
from src.stage3_dedup import run_stage3
from src.stage4_decontaminate import run_stage4
from src.stage5_verify_score import run_stage5
from src.stage6_sample_split import _format_user_prompt, get_system_prompt, run_stage6


def _export_raw_baseline(raw_rows: list[dict], out_path: Path, dialect: str = "duckdb") -> None:
    """Save 1 uncurated raw candidate per prompt for the Raw vs Curated ablation."""
    sys_prompt = get_system_prompt(dialect)
    seen: set[str] = set()
    baseline: list[dict] = []
    for r in raw_rows:
        pid = r["prompt_id"]
        if pid in seen or not r.get("sql"):
            continue
        seen.add(pid)
        baseline.append(
            {
                "id": f"raw_{pid}",
                "prompt_id": pid,
                "schema": r["schema"],
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": _format_user_prompt(r["schema"], r["question"])},
                    {"role": "assistant", "content": f"```sql\n{r['sql']}\n```"},
                ],
            }
        )
    save_jsonl(baseline, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SynthForge-SQL pipeline.")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--backend", choices=["mock", "openai_compatible"], default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None, help="Override both expansion and teacher model")
    parser.add_argument("--num-prompts", type=int, default=None)
    parser.add_argument("--candidates", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--no-include-seeds", action="store_true", help="Generate 100% synthetic prompts only")
    parser.add_argument("--target-sft-size", type=int, default=None)
    parser.add_argument("--selection-strategy", choices=["deita", "stratified"], default=None)
    parser.add_argument("--val-ratio", type=float, default=None)
    parser.add_argument("--diversity-max-cosine", type=float, default=None)
    parser.add_argument("--dialect", choices=["duckdb", "sqlite"], default="duckdb")
    parser.add_argument("--spider-dir", default=None, help="Path to downloaded premai-io/spider directory")
    parser.add_argument("--download-spider", action="store_true", help="Download premai-io/spider into --spider-dir")
    parser.add_argument(
        "--embedding-backend",
        choices=["tfidf", "sentence-transformers"],
        default=None,
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    cfg_path = Path(args.config)
    config_text = cfg_path.read_text(encoding="utf-8")
    cfg = load_config(cfg_path)

    # Apply simple CLI overrides.
    if args.run_name:
        cfg.run_name = args.run_name
    if args.backend:
        cfg.llm.backend = args.backend
    if args.base_url:
        cfg.llm.base_url = args.base_url
    if args.model:
        cfg.llm.expansion_model = args.model
        cfg.llm.teacher_model = args.model
    if args.num_prompts is not None:
        cfg.generation.num_prompts = args.num_prompts
    if args.candidates is not None:
        cfg.generation.candidates_per_prompt = args.candidates
    if args.concurrency is not None:
        cfg.llm.max_concurrency = args.concurrency
    if args.no_include_seeds:
        cfg.generation.include_seed_prompts = False
    if args.target_sft_size is not None:
        cfg.sampling.target_sft_size = args.target_sft_size
    if args.selection_strategy is not None:
        cfg.sampling.selection_strategy = args.selection_strategy
    if args.val_ratio is not None:
        cfg.sampling.val_ratio = args.val_ratio
    if args.diversity_max_cosine is not None:
        cfg.sampling.diversity_max_cosine = args.diversity_max_cosine
    if args.embedding_backend:
        cfg.dedup.embedding_backend = args.embedding_backend

    dialect = "sqlite" if args.spider_dir else args.dialect
    run_dir = Path(cfg.output_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[SynthForge-SQL] Starting run '{cfg.run_name}' "
        f"(backend={cfg.llm.backend}, dialect={dialect}) -> {run_dir}",
        flush=True,
    )

    # Load static YAML inputs (or official Spider train/dev splits if --spider-dir is given).
    taxonomy = load_yaml(repo_root / "configs/taxonomy.yaml")
    personas = load_yaml(repo_root / "configs/personas.yaml")["personas"]
    heldout = load_yaml(repo_root / cfg.decontamination.heldout_path)["examples"]
    if args.spider_dir:
        from src.spider_data import download_spider, load_spider_splits

        if args.download_spider:
            download_spider(args.spider_dir)
        seeds, spider_dev = load_spider_splits(args.spider_dir, seed=cfg.seed)
        # Decontaminate against Spider dev AND our 25 custom DuckDB queries.
        heldout = spider_dev + heldout
        n_tr_dbs = len({s["schema"] for s in seeds})
        n_va_dbs = len({e["schema"] for e in spider_dev})
        print(
            f"  [Spider] Loaded {len(seeds)} train seeds ({n_tr_dbs} DBs) | "
            f"{len(spider_dev)} held-out dev eval ({n_va_dbs} disjoint DBs)",
            flush=True,
        )
    else:
        seeds = load_yaml(repo_root / "configs/seeds.yaml")["seeds"]
    save_parquet(seeds, run_dir / "00_seeds.parquet")

    funnel: list[dict] = []

    # Stage 0: Prompt Expansion + Candidate Generation
    client = LLMClient(cfg.llm, cfg.cache_path)
    try:
        prompts_rows, raw_rows, m0 = run_stage0(cfg, seeds, taxonomy, personas, client, dialect=dialect)
        llm_stats = dict(client.stats)
    finally:
        client.close()
    save_parquet(prompts_rows, run_dir / "00_expanded_prompts.parquet")
    save_parquet(raw_rows, run_dir / "01_raw_generated.parquet")
    _export_raw_baseline(raw_rows, run_dir / "01_raw_sft_baseline.jsonl", dialect=dialect)
    funnel.append(m0)
    print(f"  Stage 0 (Generate)    : {m0['prompts_total']} prompts -> {m0['output_rows']} raw candidates", flush=True)

    # Stage 1: Format & Heuristic Filters
    s1_rows, m1 = run_stage1(raw_rows, cfg.heuristics, dialect=dialect)
    save_parquet(s1_rows, run_dir / "02_heuristic_clean.parquet")
    funnel.append(m1)
    print(f"  Stage 1 (Heuristics)  : {m1['input_rows']} -> {m1['output_rows']} (dropped {m1['dropped_rows']})")

    # Stage 2: PII & Safety
    s2_rows, m2 = run_stage2(s1_rows, cfg.pii_safety)
    save_parquet(s2_rows, run_dir / "03_pii_safety_clean.parquet")
    funnel.append(m2)
    print(
        f"  Stage 2 (PII/Safety)  : {m2['input_rows']} -> {m2['output_rows']} "
        f"(dropped {m2['dropped_rows']}, redacted {m2['pii_redacted_rows']})"
    )

    # Stage 3: 3-Layer Prompt-Level Deduplication
    s3_rows, m3 = run_stage3(s2_rows, cfg.dedup)
    save_parquet(s3_rows, run_dir / "04_deduped.parquet")
    funnel.append(m3)
    print(
        f"  Stage 3 (Dedup)       : {m3['input_rows']} -> {m3['output_rows']} "
        f"({m3['dropped_prompts']} duplicate prompts dropped)"
    )

    # Stage 4: Benchmark Decontamination
    s4_rows, m4 = run_stage4(s3_rows, heldout, cfg.decontamination, cfg.dedup)
    save_parquet(s4_rows, run_dir / "05_decontaminated.parquet")
    funnel.append(m4)
    print(
        f"  Stage 4 (Decontam.)   : {m4['input_rows']} -> {m4['output_rows']} "
        f"({m4['dropped_prompts']} leaky prompts dropped)"
    )

    # Stage 5: Execution Verification & DEITA Scoring
    s5_rows, m5 = run_stage5(s4_rows, cfg.verification, dialect=dialect)
    save_parquet(s5_rows, run_dir / "06_verified_scored.parquet")
    funnel.append(m5)
    print(
        f"  Stage 5 (Verify/Score): {m5['passed_rows']}/{m5['input_rows']} candidates passed "
        f"({m5['verified_prompts']}/{m5['input_prompts']} prompts verified)",
        flush=True,
    )

    # Stage 6: Diversity Sampling & SFT / DPO / RLVR Splitting
    splits, m6 = run_stage6(s5_rows, cfg.sampling, cfg.dedup, seed=cfg.seed, dialect=dialect)
    save_parquet(splits["sft_train"], run_dir / "07_curated_sft_train.parquet")
    save_parquet(splits["sft_val"], run_dir / "07_curated_sft_val.parquet")
    save_jsonl(splits["sft_train"], run_dir / "07_curated_sft_train.jsonl")
    save_jsonl(splits["sft_val"], run_dir / "07_curated_sft_val.jsonl")
    save_parquet(splits["dpo_train"], run_dir / "07_curated_dpo_train.parquet")
    save_parquet(splits["dpo_val"], run_dir / "07_curated_dpo_val.parquet")
    save_jsonl(splits["dpo_train"], run_dir / "07_curated_dpo_train.jsonl")
    save_jsonl(splits["dpo_val"], run_dir / "07_curated_dpo_val.jsonl")
    save_parquet(splits["rlvr"], run_dir / "07_curated_rlvr.parquet")
    funnel.append(m6)
    print(
        f"  Stage 6 (Sample/Split): SFT={m6['sft_train']} train / {m6['sft_val']} val | "
        f"DPO={m6['dpo_train']} train / {m6['dpo_val']} val | RLVR={m6['rlvr_total']}"
    )

    # Lineage manifest, funnel JSON, plots & DATASET_CARD.md
    write_reports(run_dir, repo_root, cfg, config_text, funnel, llm_stats, splits)
    print(f"[Done] Report saved to {run_dir / 'DATASET_CARD.md'}")


if __name__ == "__main__":
    main()
