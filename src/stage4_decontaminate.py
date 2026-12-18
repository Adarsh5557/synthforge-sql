"""Stage 4: Benchmark Decontamination (n-gram + Embedding Check).

Prevents evaluation cheating by dropping any synthetic prompt (and all of its
candidates) that matches or closely paraphrases a question in heldout_eval.yaml.
"""

from collections import Counter

from src.config import DecontaminationConfig, DedupConfig
from src.embeddings import embed_pair
from src.io_utils import normalize_text


def _word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = text.split()
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def run_stage4(
    rows: list[dict],
    heldout_examples: list[dict],
    cfg: DecontaminationConfig,
    dedup_cfg: DedupConfig,
) -> tuple[list[dict], dict]:
    """Drop prompts that leak any held-out evaluation benchmark question."""
    if not rows or not heldout_examples:
        return rows, {
            "stage": "4_decontaminate",
            "heldout_size": len(heldout_examples),
            "input_rows": len(rows),
            "output_rows": len(rows),
            "dropped_rows": 0,
            "drop_reasons": {},
        }

    # Build lookup structures from held-out questions.
    heldout_norm = [normalize_text(ex["question"]) for ex in heldout_examples]
    heldout_exact = set(heldout_norm)
    heldout_ngrams: set[tuple[str, ...]] = set()
    for text in heldout_norm:
        heldout_ngrams.update(_word_ngrams(text, cfg.ngram_size))

    # Extract unique prompts from surviving rows.
    prompt_text: dict[str, str] = {}
    for r in rows:
        prompt_text.setdefault(r["prompt_id"], r["question"])
    pids = list(prompt_text.keys())

    # 1. Exact & n-gram lexical check
    contaminated: set[str] = set()
    reasons: Counter[str] = Counter()
    remaining_pids: list[str] = []
    for pid in pids:
        norm_q = normalize_text(prompt_text[pid])
        if norm_q in heldout_exact:
            contaminated.add(pid)
            reasons["exact_benchmark_match"] += 1
            continue
        if heldout_ngrams and (_word_ngrams(norm_q, cfg.ngram_size) & heldout_ngrams):
            contaminated.add(pid)
            reasons[f"{cfg.ngram_size}gram_overlap"] += 1
            continue
        remaining_pids.append(pid)

    # 2. Embedding cosine similarity check (catches paraphrased leaks!)
    if remaining_pids:
        train_vecs, eval_vecs = embed_pair(
            [prompt_text[pid] for pid in remaining_pids],
            [ex["question"] for ex in heldout_examples],
            backend=dedup_cfg.embedding_backend,
            model_name=dedup_cfg.embedding_model,
        )
        # Matrix of shape (num_remaining_prompts, num_heldout)
        sim_matrix = train_vecs @ eval_vecs.T
        max_sims = sim_matrix.max(axis=1)
        for pid, sim in zip(remaining_pids, max_sims):
            if float(sim) >= cfg.semantic_threshold:
                contaminated.add(pid)
                reasons["semantic_benchmark_leak"] += 1

    kept_rows = [r for r in rows if r["prompt_id"] not in contaminated]
    metrics = {
        "stage": "4_decontaminate",
        "heldout_size": len(heldout_examples),
        "input_prompts": len(pids),
        "output_prompts": len(pids) - len(contaminated),
        "dropped_prompts": len(contaminated),
        "input_rows": len(rows),
        "output_rows": len(kept_rows),
        "dropped_rows": len(rows) - len(kept_rows),
        "drop_reasons": dict(reasons.most_common()),
    }
    return kept_rows, metrics
