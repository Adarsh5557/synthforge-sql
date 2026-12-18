"""Stage 3: 3-Layer Prompt-Level Deduplication (Exact -> MinHash LSH -> SemDeDup).

IMPORTANT DESIGN DETAIL:
We deduplicate at the PROMPT level (`prompt_id`), NOT the candidate level!
That way, all N candidate SQL answers for the same kept prompt stay together
so Stage 5 can run majority-vote execution consensus across them.

Smart tie-breaking: we sort prompts so human seeds and prompts with MORE
surviving candidates are processed first and therefore win every duplicate pair.
"""

from collections import Counter, defaultdict

from datasketch import MinHash, MinHashLSH

from src.config import DedupConfig
from src.embeddings import embed_texts
from src.io_utils import normalize_text, sha256_text


def _make_minhash(text: str, num_perm: int, shingle_size: int) -> MinHash:
    mh = MinHash(num_perm=num_perm)
    words = text.split()
    if len(words) < shingle_size:
        shingles = [text]
    else:
        shingles = [" ".join(words[i : i + shingle_size]) for i in range(len(words) - shingle_size + 1)]
    for s in set(shingles):
        mh.update(s.encode("utf-8"))
    return mh


def run_stage3(rows: list[dict], cfg: DedupConfig) -> tuple[list[dict], dict]:
    """Deduplicate unique prompts across 3 layers, then keep their candidate rows."""
    by_prompt: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_prompt[row["prompt_id"]].append(row)

    # Smart tie-breaking priority: human seed first, then most surviving candidates, then prompt_id.
    ordered_pids = sorted(
        by_prompt.keys(),
        key=lambda pid: (
            0 if by_prompt[pid][0].get("source") == "seed" else 1,
            -len(by_prompt[pid]),
            pid,
        ),
    )

    dropped_prompts: Counter[str] = Counter()

    # --- Layer 1: Exact Dedup (SHA-256 on schema + normalized question) ---
    seen_hashes: set[str] = set()
    after_exact: list[str] = []
    for pid in ordered_pids:
        sample = by_prompt[pid][0]
        key_text = f"{sample['schema']}||{normalize_text(sample['question'])}"
        h = sha256_text(key_text)
        if h in seen_hashes:
            dropped_prompts["exact_duplicate"] += 1
            continue
        seen_hashes.add(h)
        after_exact.append(pid)

    # --- Layer 2: Fuzzy Lexical Dedup (MinHash + LSH) ---
    lsh = MinHashLSH(threshold=cfg.minhash_threshold, num_perm=cfg.minhash_num_perm)
    after_minhash: list[str] = []
    for pid in after_exact:
        sample = by_prompt[pid][0]
        norm_q = f"{sample['schema']} {normalize_text(sample['question'])}"
        mh = _make_minhash(norm_q, cfg.minhash_num_perm, cfg.minhash_shingle_size)
        if lsh.query(mh):
            dropped_prompts["minhash_near_duplicate"] += 1
            continue
        lsh.insert(pid, mh)
        after_minhash.append(pid)

    # --- Layer 3: Semantic Dedup (SemDeDup via cosine similarity) ---
    texts = [
        f"{by_prompt[pid][0]['schema']}: {by_prompt[pid][0]['question']}"
        for pid in after_minhash
    ]
    vecs = embed_texts(texts, backend=cfg.embedding_backend, model_name=cfg.embedding_model)

    kept_pids: list[str] = []
    kept_indices: list[int] = []
    for i, pid in enumerate(after_minhash):
        if kept_indices:
            # Because vecs are L2-normalized, dot product == cosine similarity.
            sims = vecs[kept_indices] @ vecs[i]
            if float(sims.max()) >= cfg.semantic_threshold:
                dropped_prompts["semantic_duplicate"] += 1
                continue
        kept_pids.append(pid)
        kept_indices.append(i)

    kept_set = set(kept_pids)
    kept_rows = [r for r in rows if r["prompt_id"] in kept_set]

    metrics = {
        "stage": "3_dedup",
        "embedding_backend": cfg.embedding_backend,
        "input_prompts": len(ordered_pids),
        "output_prompts": len(kept_pids),
        "dropped_prompts": len(ordered_pids) - len(kept_pids),
        "input_rows": len(rows),
        "output_rows": len(kept_rows),
        "dropped_rows": len(rows) - len(kept_rows),
        "drop_reasons": dict(dropped_prompts.most_common()),
    }
    return kept_rows, metrics
