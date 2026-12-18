# SynthForge-SQL

A clean, lightweight, end-to-end **synthetic Text-to-SQL data generation and 6-stage curation pipeline** — written in plain, readable Python (no heavy orchestration lock-in). It turns a handful of database schemas and starter seed questions into verified, deduplicated, decontaminated **SFT**, **DPO**, and **RLVR** datasets in versioned **Parquet** files, complete with a **lineage manifest**, **automated Dataset Card**, **funnel charts**, and a **Raw vs. Curated LoRA ablation** script.

---

## Architecture (Closed-Loop Data Factory)

```mermaid
flowchart TD
    A["Seeds & Grounding Corpus<br/>5 DuckDB Schemas + 15 Starter Seeds"] --> B["Prompt Expansion (LLM Call #1)<br/>Taxonomy × Personas × Evol-Instruct"]
    B --> C["Batched Generation Engine (LLM Call #2)<br/>Async OpenAI-Compatible Client + SQLite Cache + Budget Cap"]
    C --> D["Stage 1: Format & Heuristic Filters<br/>sqlglot AST, Read-Only Guard, Length, Repetition, Slop"]
    D --> E["Stage 2: Safety & PII Scrubbing<br/>Regex / Optional Presidio + Toxicity Filter"]
    E --> F["Stage 3: 3-Layer Prompt-Level Dedup<br/>Exact SHA-256 → MinHash LSH → SemDeDup (Cosine)"]
    F --> G["Stage 4: Benchmark Decontamination<br/>10-gram + Embedding Check vs. 25 Held-Out Eval Items"]
    G --> H["Stage 5: Verification & Scoring<br/>Sandboxed DuckDB Exec Consensus + DEITA (Q × C)"]
    H --> I["Stage 6: Diversity Sampling & Splitting<br/>Grouped Train/Val → SFT / DPO / RLVR Parquet"]
    I --> J["Lineage Manifest + DATASET_CARD.md<br/>funnel_metrics.json + PNG Charts"]
    I --> K["Downstream Data Ablation<br/>Base vs. Raw-SFT vs. Curated-SFT (LoRA)"]
    K -->|"Failure Logs"| A
```

---

## Pipeline Process (Step by Step)

| Stage | File | What It Does | Big LLM? |
| :--- | :--- | :--- | :---: |
| **Step 0** | `src/stage0_generate.py` | Expands 15 starter seeds across **6 SQL topics × 3 difficulties × 5 user personas × 5 Evol-Instruct rules**, then generates `N` candidate SQL queries per prompt with async concurrency, retries, SQLite caching (`sha256` key including `sample_idx`), and a hard USD budget cap. | Yes |
| **Stage 1** | `src/stage1_heuristics.py` | Drops truncated outputs (`finish_reason == "length"`), empty/API errors, out-of-bound lengths, repetition loops (distinct 4-gram ratio), refusal/slop boilerplate, syntax errors (`sqlglot`), and any non-read-only SQL (`DROP`, `DELETE`, `INSERT`, multi-statement). | No |
| **Stage 2** | `src/stage2_pii_safety.py` | Drops toxic/abusive rows and scrubs emails, phone numbers, SSNs, API keys, and IPs into `<EMAIL>`, `<PHONE>`, `<API_KEY>`, etc. (fast regex by default; optional Microsoft Presidio). | No |
| **Stage 3** | `src/stage3_dedup.py` | Deduplicates at the **prompt level** (keeping all `N` SQL candidates of each winning prompt intact for Stage 5 voting) across 3 layers: **Exact SHA-256 → MinHash LSH → SemDeDup**. Smart tie-breaking favors human seeds and prompts with more surviving candidates. | No |
| **Stage 4** | `src/stage4_decontaminate.py` | Compares every surviving prompt against `configs/heldout_eval.yaml` (25 hand-verified queries) using exact match, n-gram overlap, and embedding cosine similarity to remove benchmark leaks before training. | No |
| **Stage 5** | `src/stage5_verify_score.py` | Runs every candidate inside a fresh, isolated in-memory **DuckDB** (`enable_external_access = false`) across 5 realistic schemas (with `NULL`s, refunded/cancelled rows, ties, and zero-match rows for `LEFT JOIN`s). Compares against `gold_sql` for seeds or **strict-majority execution consensus** for newly expanded prompts (dropping ties), then computes a **DEITA** score `quality × complexity`. | No |
| **Stage 6** | `src/stage6_sample_split.py` | Picks the cleanest passing SQL per verified prompt, applies greedy cosine-diversity selection sorted by DEITA score (favoring `0 < pass@N < 1` "sweet-spot" prompts), splits **by `prompt_id`** (zero train/val leakage), and exports **SFT**, **DPO** (pairing passing `chosen` with length-controlled failing `rejected`), and **RLVR** splits. | No |
| **Report** | `src/report.py` | Writes `funnel_metrics.json`, `lineage_manifest.json` (git SHA, config hash, models, token/cost stats, cost per curated example), `DATASET_CARD.md`, `funnel_chart.png`, and `distribution_chart.png`. | No |

---

## Key Design Choices
- **Prompt-level dedup (not row-level):** Running Exact/MinHash/SemDeDup on unique prompts prevents accidentally deleting the `N` candidate SQL queries needed for execution consensus in Stage 5.
- **Execution verification without hand-writing gold SQL for every prompt:** Starter seeds verify against `gold_sql`; newly evolved prompts verify via **strict-majority normalized result-set consensus** (sorting rows only when `ORDER BY` is absent, rounding floats/decimals). Ties are dropped rather than guessed.
- **Defense-in-depth SQL sandboxing:** Both `sqlglot` AST filtering (single `SELECT`/`UNION` only) and DuckDB `SET enable_external_access = false;` on a disposable `:memory:` connection.
- **Resumable caching:** `LLMClient` caches every completion in SQLite keyed by `sha256(backend, prompt_version, model, temperature, sample_idx, messages)`. Restarting after a crash or rate limit skips already-finished calls.
- **Reusable domain-agnostic core:** The curation funnel (`stage1`–`stage6`), cache, Parquet lineage, and reporting are cleanly separated from the SQL verifier — swapping `schemas.py` + `execute_sql` adapts the pipeline to Python unit tests, SymPy math, or agent trajectories.
- **Backend flexibility:** Works with any **OpenAI-compatible** endpoint (`vLLM`, `SGLang`, OpenAI, Groq, OpenRouter, Gemini, Ollama) plus a **$0 offline `mock` mode** for fast local smoke tests and CI.

---

## Repository Structure

```text
synthforge-sql/
├── README.md
├── pyproject.toml
├── launch_hf_ablation.ps1        # Single-command Hugging Face Jobs vLLM + LoRA ablation launcher
├── configs/
│   ├── pipeline.yaml             # All tunable hyperparameters & backend settings
│   ├── taxonomy.yaml             # 6 SQL topics × 3 difficulties × 5 Evol-Instruct rules
│   ├── personas.yaml             # 5 realistic user personas
│   ├── seeds.yaml                # 15 starter (schema, question, gold_sql) examples across 5 DBs
│   └── heldout_eval.yaml         # 25 strictly held-out eval pairs (5 per DB)
├── src/
│   ├── config.py                 # Pydantic config models & YAML loaders
│   ├── schemas.py                # 5 populated DuckDB DBs (ecommerce, saas, school, hospital, hr)
│   ├── io_utils.py               # Parquet, JSON, JSONL, hashing & normalization helpers
│   ├── embeddings.py             # Shared TF-IDF (CPU) / sentence-transformers (dense) embeddings
│   ├── llm_client.py             # Async OpenAI-compatible client + SQLite cache + retries + budget cap
│   ├── stage0_generate.py        # Prompt expansion + batched N-candidate SQL generation
│   ├── stage1_heuristics.py      # AST syntax, read-only guard, length, repetition & slop filters
│   ├── stage2_pii_safety.py      # PII redaction (regex / optional Presidio) & safety filter
│   ├── stage3_dedup.py           # Exact SHA-256 -> MinHash LSH -> SemDeDup
│   ├── stage4_decontaminate.py   # n-gram + embedding decontamination vs. heldout_eval.yaml
│   ├── stage5_verify_score.py    # DuckDB execution consensus verifier + DEITA (Q × C) scoring
│   ├── stage6_sample_split.py    # Diversity selection + grouped SFT / DPO / RLVR splits
│   ├── report.py                 # Lineage manifest, funnel metrics, DATASET_CARD.md & charts
│   ├── run_pipeline.py           # Main CLI runner (Stage 0 -> Stage 6 -> Report)
│   ├── train_ablation.py         # Minimal LoRA SFT script (prompt-masked -100) for Raw vs. Curated
│   └── eval_sql.py               # DuckDB execution accuracy evaluator + failure log export
└── tests/
    └── test_pipeline.py          # Offline unit & end-to-end tests (includes all 40 seed/eval SQLs)
```

---

## Quickstart

### 1. Install (CPU-only core)
```bash
uv venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
uv pip install -e ".[dev]"
```
Optional extras:
- Dense embeddings (recommended for real runs): `uv pip install -e ".[embeddings]"`
- Microsoft Presidio PII analyzer: `uv pip install -e ".[pii]"`
- LoRA ablation training/eval (GPU): `uv pip install -e ".[train]"`

### 2. Run unit & end-to-end tests ($0, offline)
```bash
pytest -v
```

### 3. Run the offline smoke test ($0, verifies all 6 stages & generates reports)
```bash
python -m src.run_pipeline --config configs/pipeline.yaml --run-name smoke_v1
```
Inspect the immutable versioned outputs under `artifacts/runs/smoke_v1/`:
```text
artifacts/runs/smoke_v1/
├── 00_seeds.parquet
├── 00_expanded_prompts.parquet
├── 01_raw_generated.parquet
├── 01_raw_sft_baseline.jsonl
├── 02_heuristic_clean.parquet
├── 03_pii_safety_clean.parquet
├── 04_deduped.parquet
├── 05_decontaminated.parquet
├── 06_verified_scored.parquet
├── 07_curated_sft_train.parquet   (+ .jsonl)
├── 07_curated_sft_val.parquet     (+ .jsonl)
├── 07_curated_dpo_train.parquet   (+ .jsonl)
├── 07_curated_dpo_val.parquet     (+ .jsonl)
├── 07_curated_rlvr.parquet
├── funnel_metrics.json
├── lineage_manifest.json
├── funnel_chart.png
├── distribution_chart.png
└── DATASET_CARD.md
```

### 4. Run with a real teacher LLM (vLLM or OpenAI-compatible API)
```bash
# Example: Groq / OpenRouter / OpenAI
export OPENAI_API_KEY="your-key"   # PowerShell: $env:OPENAI_API_KEY="your-key"
python -m src.run_pipeline \
  --run-name real_v1 \
  --backend openai_compatible \
  --base-url https://api.groq.com/openai/v1 \
  --model llama-3.3-70b-versatile \
  --num-prompts 300 \
  --candidates 6 \
  --embedding-backend sentence-transformers
```
Or launch the full **vLLM generation + curation + Base vs. Raw-SFT vs. Curated-SFT ablation** on a single GPU via Hugging Face Jobs using `launch_hf_ablation.ps1` (update `RepoUrl` and `HubRepo` first).

---

## Verified Local Smoke-Test Funnel (`smoke_v1`, offline `mock` backend)

> **Note:** The table below is from the built-in `$0` offline `mock` smoke test (with `tfidf` embeddings and seeded synthetic defects) verifying that every filter and split works end-to-end — not a real LLM training run.

| Stage | In | Out | Dropped | % of Raw | Top Drop Reasons |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `0_generate` | 180 | 180 | 0 | 100.0% | — |
| `1_heuristics` | 180 | 162 | 18 | 90.0% | `truncated_length`: 9, `repetition_loop`: 9 |
| `2_pii_safety` | 162 | 158 | 4 | 87.8% | `toxic_or_abusive`: 4 *(+ 4 rows email-redacted)* |
| `3_dedup` *(prompt-level)* | 158 | 132 | 26 | 73.3% | `semantic_duplicate`: 4, `minhash_near_duplicate`: 3, `exact_duplicate`: 1 *(prompts)* |
| `4_decontaminate` *(prompt-level)* | 132 | 129 | 3 | 71.7% | `exact_benchmark_match`: 1 *(prompt)* |
| `5_verify_score` | 129 | 85 | 44 | 47.2% | `disagreed_with_consensus`: 17, `wrong_result_vs_gold`: 15, `consensus_tie`: 8 |
| `6_sample_split` *(unique prompts)* | 32 | 32 | 0 | 17.8% | 27 SFT train / 5 val · 13 DPO train / 2 val · 32 RLVR |
