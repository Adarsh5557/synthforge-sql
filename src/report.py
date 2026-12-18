"""Generate lineage_manifest.json, funnel_metrics.json, DATASET_CARD.md, and charts."""

import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless backend so plotting works on servers without a screen
import matplotlib.pyplot as plt
import numpy as np

from src.config import PipelineConfig
from src.io_utils import save_json, sha256_text


def _git_sha(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-c", f"safe.directory={repo_root.as_posix()}", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "uncommitted"


def _distinct_n(texts: list[str], n: int) -> float:
    tokens_all = [t.lower().split() for t in texts]
    ngrams = [
        tuple(toks[i : i + n])
        for toks in tokens_all
        if len(toks) >= n
        for i in range(len(toks) - n + 1)
    ]
    return round(len(set(ngrams)) / len(ngrams), 4) if ngrams else 0.0


def _plot_funnel(funnel: list[dict], out_path: Path) -> None:
    labels = [
        "Raw\nGenerated",
        "Stage 1\nHeuristics",
        "Stage 2\nPII & Safety",
        "Stage 3\nDedup",
        "Stage 4\nDecontam.",
        "Stage 5\nVerified SQL",
        "Stage 6\nFinal SFT",
    ]
    counts = [m["output_rows"] for m in funnel]
    colors = ["#1e3a8a", "#1d4ed8", "#0369a1", "#0e7490", "#0f766e", "#d97706", "#059669"]

    fig, ax = plt.subplots(figsize=(9, 4.4))
    bars = ax.bar(labels, counts, color=colors, edgecolor="#0f172a", linewidth=0.6)
    max_c = max(counts) if counts else 1
    for bar, c in zip(bars, counts):
        pct = (100.0 * c / counts[0]) if counts[0] else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            c + max_c * 0.02,
            f"{c}\n({pct:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_ylim(0, max_c * 1.22 if max_c else 10)
    ax.set_ylabel("Row Count")
    ax.set_title("SynthForge-SQL — 6-Stage Curation Funnel")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_distribution(sft_all: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))

    schema_counts = Counter(r["schema"] for r in sft_all)
    if schema_counts:
        top_items = sorted(schema_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:12]
        keys = [k for k, _ in top_items]
        vals = [v for _, v in top_items]
        axes[0].bar(keys, vals, color="#2563eb", edgecolor="#0f172a", linewidth=0.6)
    n_schemas = len(schema_counts)
    title = f"Top 12 Curated Schemas (of {n_schemas})" if n_schemas > 12 else "Curated SFT by Database Schema"
    axes[0].set_title(title)
    axes[0].set_ylabel("Examples")
    axes[0].tick_params(axis="x", rotation=35, labelsize=8)
    for lbl in axes[0].get_xticklabels():
        lbl.set_ha("right")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    diff_counts = Counter(r["difficulty_bucket"] for r in sft_all)
    if diff_counts:
        keys = ["sweet_spot", "easy_all_pass"]
        vals = [diff_counts.get(k, 0) for k in keys]
        labels = ["Sweet Spot\n(0 < pass@N < 1)", "Easy\n(pass@N = 1)"]
        axes[1].bar(labels, vals, color=["#059669", "#64748b"], edgecolor="#0f172a", linewidth=0.6)
    axes[1].set_title("Execution Pass-Rate Bucket")
    axes[1].set_ylabel("Examples")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_reports(
    run_dir: Path,
    repo_root: Path,
    cfg: PipelineConfig,
    config_text: str,
    funnel: list[dict],
    llm_stats: dict,
    splits: dict[str, list[dict]],
) -> None:
    """Save funnel_metrics.json, lineage_manifest.json, plots, and DATASET_CARD.md."""
    sft_all = splits["sft_train"] + splits["sft_val"]
    dpo_total = len(splits["dpo_train"]) + len(splits["dpo_val"])
    sql_lens = [len(r["sql"]) for r in sft_all] or [0]
    questions = [r["question"] for r in sft_all]

    cost_usd = float(llm_stats.get("estimated_cost_usd", 0.0))
    cost_per_curated = round(cost_usd / len(sft_all), 6) if sft_all else 0.0

    save_json({"funnel": funnel, "llm_stats": llm_stats}, run_dir / "funnel_metrics.json")

    manifest = {
        "run_name": cfg.run_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(repo_root),
        "config_sha256": sha256_text(config_text)[:16],
        "seed": cfg.seed,
        "llm_backend": cfg.llm.backend,
        "is_mock_smoke_test": cfg.llm.backend == "mock",
        "expansion_model": cfg.llm.expansion_model,
        "teacher_model": cfg.llm.teacher_model,
        "prompt_version": cfg.llm.prompt_version,
        "embedding_backend": cfg.dedup.embedding_backend,
        "llm_stats": llm_stats,
        "cost_per_curated_sft_usd": cost_per_curated,
        "outputs": {k: len(v) for k, v in splits.items()},
    }
    save_json(manifest, run_dir / "lineage_manifest.json")

    _plot_funnel(funnel, run_dir / "funnel_chart.png")
    _plot_distribution(sft_all, run_dir / "distribution_chart.png")

    raw_n = funnel[0]["output_rows"] if funnel else 0
    s4 = funnel[4] if len(funnel) > 4 else {}
    s2 = funnel[2] if len(funnel) > 2 else {}

    banner = ""
    if cfg.llm.backend == "mock":
        banner = (
            "> **NOTE — Offline Mock Smoke Test:** This run used `llm.backend = \"mock\"` "
            "($0 offline test data) to verify all 6 curation stages. Switch to "
            "`openai_compatible` (vLLM / API) to generate a real training dataset.\n\n"
        )

    rows_md = []
    for m in funnel:
        in_r = m.get("input_rows", m["output_rows"])
        out_r = m["output_rows"]
        drop = m.get("dropped_rows", max(0, in_r - out_r))
        pct = f"{(100.0 * out_r / raw_n):.1f}%" if raw_n else "0%"
        top_reason = ", ".join(f"`{k}`: {v}" for k, v in list(m.get("drop_reasons", {}).items())[:3]) or "—"
        rows_md.append(f"| `{m['stage']}` | {in_r} | {out_r} | {drop} | {pct} | {top_reason} |")

    card = f"""# Dataset Card — `SynthForge-SQL` (`{cfg.run_name}`)

{banner}- **Created (UTC):** `{manifest['created_utc']}`
- **Git SHA / Config Hash:** `{manifest['git_sha']}` / `{manifest['config_sha256']}`
- **Backend / Teacher:** `{cfg.llm.backend}` / `{cfg.llm.teacher_model}`
- **Embedding Backend:** `{cfg.dedup.embedding_backend}`

## 1. Final Dataset Splits
| Split | Rows | File |
| :--- | ---: | :--- |
| SFT Train | {len(splits['sft_train'])} | `07_curated_sft_train.parquet` (+ `.jsonl`) |
| SFT Val | {len(splits['sft_val'])} | `07_curated_sft_val.parquet` (+ `.jsonl`) |
| DPO Train | {len(splits['dpo_train'])} | `07_curated_dpo_train.parquet` (+ `.jsonl`) |
| DPO Val | {len(splits['dpo_val'])} | `07_curated_dpo_val.parquet` (+ `.jsonl`) |
| RLVR Prompts | {len(splits['rlvr'])} | `07_curated_rlvr.parquet` |

## 2. 6-Stage Curation Funnel
| Stage | In | Out | Dropped | % of Raw | Top Drop Reasons |
| :--- | ---: | ---: | ---: | ---: | :--- |
{chr(10).join(rows_md)}

*(Note: Stage 6 selects 1 best verified SQL per unique prompt, so the count drops from total passing candidates to unique diverse prompts.)*

![Curation Funnel](funnel_chart.png)

## 3. Quality, Safety, Diversity & Decontamination Audit
- **PII Redacted Rows (Stage 2):** `{s2.get('pii_redacted_rows', 0)}` (entities: `{s2.get('pii_entity_counts', {})}`)
- **Decontamination Hits (Stage 4):** `{s4.get('dropped_prompts', 0)}` prompts removed against `{s4.get('heldout_size', 0)}` held-out eval items (`{s4.get('drop_reasons', {})}`)
- **Question Diversity:** Distinct-2 = `{_distinct_n(questions, 2)}`, Distinct-4 = `{_distinct_n(questions, 4)}`
- **SQL Length (chars) p50 / p90 / p99:** `{int(np.percentile(sql_lens, 50))}` / `{int(np.percentile(sql_lens, 90))}` / `{int(np.percentile(sql_lens, 99))}`
- **DPO Pairs Created:** `{dpo_total}`

![Distribution](distribution_chart.png)

## 4. Cost & Caching
- **Total LLM Requests:** `{llm_stats['requests']}` (`{llm_stats['cache_hits']}` cache hits, `{llm_stats['api_calls']}` new calls)
- **Tokens (In / Out):** `{llm_stats['input_tokens']}` / `{llm_stats['output_tokens']}`
- **Estimated API Cost:** `${cost_usd:.4f}` (`${cost_per_curated:.6f}` per curated SFT example)
"""
    (run_dir / "DATASET_CARD.md").write_text(card, encoding="utf-8")
