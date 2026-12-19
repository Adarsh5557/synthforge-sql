"""Stage 6: DEITA Diversity Selection & SFT / DPO / RLVR Dataset Splitting.

1. Pick the single cleanest passing SQL candidate per verified prompt.
2. Sort prompts by `deita_score = quality_score * complexity_score` (descending),
   preferring `sweet_spot` prompts (0 < pass@N < 1).
3. Greedily add a prompt only if its cosine similarity to all already-selected
   prompts is below `diversity_max_cosine` (DEITA diversity selection).
4. Split by `prompt_id` into train / val (zero leakage across splits!).
5. Build DPO `(chosen, rejected)` pairs using length-controlled failing candidates
   from the same prompt (preferring wrong-logic queries over syntax errors).
"""

import random
from collections import defaultdict

from src.config import DedupConfig, SamplingConfig
from src.embeddings import embed_texts
from src.schemas import get_ddl

def get_system_prompt(dialect: str = "duckdb") -> str:
    """Return the exact system prompt shared by generation, training, and evaluation."""
    name = "SQLite" if dialect == "sqlite" else "DuckDB"
    return (
        f"You are a precise {name} SQL analyst. Write a single valid read-only "
        f"{name} SELECT query answering the user's question based on the given schema. "
        "Return ONLY the SQL query inside a ```sql ... ``` code block."
    )


SYSTEM_PROMPT = get_system_prompt("duckdb")


def _format_user_prompt(schema_name: str, question: str) -> str:
    return f"Schema:\n{get_ddl(schema_name)}\n\nQuestion: {question}"


def _complexity_bucket(score: float) -> str:
    """Group AST complexity (1.0-5.0) into easy / medium / hard buckets."""
    if score <= 1.6:
        return "easy"
    if score <= 2.6:
        return "medium"
    return "hard"


def _pick_best_passing(passing_rows: list[dict], prefer_concise: bool = False) -> dict:
    """Among verified passing candidates for one prompt, pick the cleanest SQL."""
    if prefer_concise:
        # In stratified mode, prefer the shortest equivalent verified SQL (avoids bloated CTEs/JOINs).
        return sorted(
            passing_rows,
            key=lambda r: (len(r["sql"]), -r["quality_score"], r["candidate_idx"]),
        )[0]
    return sorted(
        passing_rows,
        key=lambda r: (-r["deita_score"], len(r["sql"]), r["candidate_idx"]),
    )[0]


def _pick_best_rejected(chosen: dict, failed_rows: list[dict], max_len_ratio: float) -> dict | None:
    """Pick a plausible failing candidate for DPO without extreme length imbalance.

    Prefers `disagreed_with_consensus` / `wrong_result_vs_gold` (runs, wrong logic)
    over `exec_error`, because plausible-but-wrong negatives teach sharper boundaries!
    """
    chosen_len = max(len(chosen["sql"]), 1)
    eligible = []
    for r in failed_rows:
        if r["sql"].strip().lower() == chosen["sql"].strip().lower():
            continue
        rej_len = max(len(r["sql"]), 1)
        ratio = max(chosen_len / rej_len, rej_len / chosen_len)
        if ratio <= max_len_ratio:
            eligible.append(r)

    if not eligible:
        return None

    return sorted(
        eligible,
        key=lambda r: (
            0 if r["failure_reason"] in ("disagreed_with_consensus", "wrong_result_vs_gold") else 1,
            abs(len(r["sql"]) - chosen_len),
        ),
    )[0]


def _greedy_diverse_select(
    candidates: list[dict],
    vecs,
    indices: list[int],
    limit: int,
    max_cosine: float,
    already_selected_idx: list[int],
) -> list[int]:
    """Greedily pick up to `limit` indices keeping cosine similarity below `max_cosine`."""
    picked: list[int] = []
    seen = list(already_selected_idx)
    for i in indices:
        if len(picked) >= limit:
            break
        if seen and float((vecs[seen] @ vecs[i]).max()) >= max_cosine:
            continue
        picked.append(i)
        seen.append(i)
    return picked


def run_stage6(
    annotated_rows: list[dict],
    cfg: SamplingConfig,
    dedup_cfg: DedupConfig,
    seed: int = 42,
    dialect: str = "duckdb",
    bucket_ratios: dict[str, float] | None = None,
) -> tuple[dict[str, list[dict]], dict]:
    """Select diverse verified examples and return SFT, DPO, and RLVR splits.

    Supports two selection strategies:
      - "deita": greedy top-(quality * complexity) descending (may skew toward hard/JOIN queries).
      - "stratified": match easy/medium/hard quotas (e.g., from training seeds) while ranking
        within each bucket by highest verification quality and concise SQL + cosine diversity.
    """
    by_prompt: dict[str, list[dict]] = defaultdict(list)
    for r in annotated_rows:
        by_prompt[r["prompt_id"]].append(r)

    prefer_concise = cfg.selection_strategy == "stratified"
    best_per_prompt: list[dict] = []
    for pid, group in by_prompt.items():
        passing = [r for r in group if r["verified_passed"]]
        if passing:
            best_per_prompt.append(_pick_best_passing(passing, prefer_concise=prefer_concise))

    # Deterministic base ordering before embedding.
    best_per_prompt.sort(key=lambda r: r["prompt_id"])
    texts = [f"{r['schema']}: {r['question']}" for r in best_per_prompt]
    vecs = embed_texts(texts, backend=dedup_cfg.embedding_backend, model_name=dedup_cfg.embedding_model)

    selected_idx: list[int] = []
    if cfg.selection_strategy == "stratified" and best_per_prompt:
        ratios = bucket_ratios or {"easy": 0.50, "medium": 0.40, "hard": 0.10}
        total_w = sum(ratios.values()) or 1.0
        quotas = {
            b: int(round(cfg.target_sft_size * ratios.get(b, 0.0) / total_w))
            for b in ("easy", "medium", "hard")
        }
        buckets: dict[str, list[int]] = {"easy": [], "medium": [], "hard": []}
        for i, row in enumerate(best_per_prompt):
            buckets[_complexity_bucket(row["complexity_score"])].append(i)

        # Within each bucket, rank by highest pass_rate & quality_score, then concise SQL.
        for b in ("easy", "medium", "hard"):
            buckets[b].sort(
                key=lambda i: (
                    -best_per_prompt[i]["pass_rate"],
                    -best_per_prompt[i]["quality_score"],
                    len(best_per_prompt[i]["sql"]),
                    best_per_prompt[i]["prompt_id"],
                )
            )
            picked = _greedy_diverse_select(
                best_per_prompt, vecs, buckets[b], quotas[b], cfg.diversity_max_cosine, selected_idx
            )
            selected_idx.extend(picked)

        # Top up any remaining slots (if a bucket had fewer rows than its quota) from medium -> easy -> hard.
        remaining_slots = cfg.target_sft_size - len(selected_idx)
        if remaining_slots > 0:
            chosen_set = set(selected_idx)
            leftovers = [i for b in ("easy", "medium", "hard") for i in buckets[b] if i not in chosen_set]
            selected_idx.extend(
                _greedy_diverse_select(
                    best_per_prompt, vecs, leftovers, remaining_slots, cfg.diversity_max_cosine, selected_idx
                )
            )
    else:
        # Original DEITA ranking: descending by (Q x C) with +0.5 nudge for sweet_spot.
        order = sorted(
            range(len(best_per_prompt)),
            key=lambda i: (
                -(
                    best_per_prompt[i]["deita_score"]
                    + (0.5 if best_per_prompt[i]["difficulty_bucket"] == "sweet_spot" else 0.0)
                ),
                best_per_prompt[i]["prompt_id"],
            ),
        )
        selected_idx = _greedy_diverse_select(
            best_per_prompt, vecs, order, cfg.target_sft_size, cfg.diversity_max_cosine, []
        )

    selected = [best_per_prompt[i] for i in selected_idx]

    # Grouped train/val split by prompt_id so the same question never sits in both splits.
    rng = random.Random(seed)
    sel_pids = [r["prompt_id"] for r in selected]
    rng.shuffle(sel_pids)
    n_val = max(1, int(round(len(sel_pids) * cfg.val_ratio))) if (cfg.val_ratio > 0 and len(sel_pids) >= 5) else 0
    val_pids = set(sel_pids[:n_val])

    sft_train, sft_val = [], []
    dpo_train, dpo_val = [], []
    rlvr_rows = []

    sys_prompt = get_system_prompt(dialect)
    for row in selected:
        pid = row["prompt_id"]
        user_prompt = _format_user_prompt(row["schema"], row["question"])
        is_val = pid in val_pids

        sft_item = {
            "id": f"sft_{pid}",
            "prompt_id": pid,
            "schema": row["schema"],
            "topic": row["topic"],
            "difficulty": row["difficulty"],
            "difficulty_bucket": row["difficulty_bucket"],
            "source": row["source"],
            "question": row["question"],
            "sql": row["sql"],
            "pass_rate": row["pass_rate"],
            "quality_score": row["quality_score"],
            "complexity_score": row["complexity_score"],
            "deita_score": row["deita_score"],
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": f"```sql\n{row['sql']}\n```"},
            ],
        }
        (sft_val if is_val else sft_train).append(sft_item)

        rlvr_rows.append(
            {
                "id": f"rlvr_{pid}",
                "prompt_id": pid,
                "schema": row["schema"],
                "difficulty": row["difficulty"],
                "question": row["question"],
                "prompt": user_prompt,
                "reference_sql": row["sql"],
                "result_signature": row["result_signature"],
            }
        )

        # Build a DPO pair if this prompt also has a plausible failing candidate.
        failed = [r for r in by_prompt[pid] if not r["verified_passed"]]
        rejected = _pick_best_rejected(row, failed, cfg.dpo_max_length_ratio)
        if rejected is not None:
            dpo_item = {
                "id": f"dpo_{pid}",
                "prompt_id": pid,
                "schema": row["schema"],
                "prompt": user_prompt,
                "chosen": f"```sql\n{row['sql']}\n```",
                "rejected": f"```sql\n{rejected['sql']}\n```",
                "chosen_score": row["quality_score"],
                "rejected_score": rejected["quality_score"],
                "margin": round(row["quality_score"] - rejected["quality_score"], 2),
                "rejection_reason": rejected["failure_reason"],
            }
            (dpo_val if is_val else dpo_train).append(dpo_item)

    splits = {
        "sft_train": sft_train,
        "sft_val": sft_val,
        "dpo_train": dpo_train,
        "dpo_val": dpo_val,
        "rlvr": rlvr_rows,
    }
    metrics = {
        "stage": "6_sample_split",
        "selection_strategy": cfg.selection_strategy,
        "input_rows": len(best_per_prompt),
        "verified_unique_prompts": len(best_per_prompt),
        "selected_sft_total": len(selected),
        "sft_train": len(sft_train),
        "sft_val": len(sft_val),
        "dpo_train": len(dpo_train),
        "dpo_val": len(dpo_val),
        "rlvr_total": len(rlvr_rows),
        "dropped_rows": len(best_per_prompt) - len(selected),
        "dropped_by_diversity_or_cap": len(best_per_prompt) - len(selected),
        "output_rows": len(selected),
    }
    return splits, metrics
