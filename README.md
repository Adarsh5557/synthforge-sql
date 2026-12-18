# SynthForge-SQL

A clean, lightweight, end-to-end **synthetic Text-to-SQL data generation and 6-stage curation pipeline** — written in plain, readable Python (no heavy orchestration lock-in). It turns database schemas and starter seeds into verified, deduplicated, decontaminated **SFT**, **DPO**, and **RLVR** datasets in versioned **Parquet** files, complete with a **lineage manifest**, **automated Dataset Card**, **funnel charts**, and a **controlled Base vs. Raw vs. Curated LoRA ablation** evaluated on the official **Spider Dev** benchmark (**1,034 queries across 20 strictly unseen databases**).

- **Published Dataset & Full Eval Artifacts (HF Hub):** [`Adarshraj31415/synthforge-sql`](https://huggingface.co/datasets/Adarshraj31415/synthforge-sql) (`spider_v1`)
- **Teacher / Student (`spider_v1`):** `Qwen/Qwen2.5-Coder-14B-Instruct` (vLLM, prefix caching) → `Qwen/Qwen2.5-1.5B-Instruct` (LoRA SFT, `r=16`, 2 epochs, `lr=1e-4`, effective batch size `16`)
- **Compute:** Single Hugging Face Jobs `a100-large` (80 GB) — `17.9 min` for 13,000 teacher calls (`5.62M` in / `727k` out tokens) + curation + Base eval, `24.1 min` for all 3 LoRA ablations & evals (`~$1.75` end-to-end compute, `~$2.18` incl. retries).

---

## Real Ablation Results (`spider_v1` — Official Spider Dev, `n = 1,034`, 20 Unseen DBs)

![Spider Dev Ablation](assets/ablation_chart.png)

| Model (`Qwen/Qwen2.5-1.5B-Instruct`) | Train Rows (100% Synthetic) | Execution Accuracy (`n=1,034`) | Δ vs. Base | Valid SQL Rate | Final Train Loss | Train Time (A100) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base (0-shot)** | 0 | 46.42% (480) | — | 73.79% | — | — |
| **Raw SFT (1,000)** *(uncurated)* | 1,000 | 58.99% (610) | **+12.57%** (+130) | 85.11% | 0.1439 | 232s |
| **Raw SFT (All)** *(uncurated)* | 2,600 | **59.77%** (618) | **+13.35%** (+138) | **85.59%** | 0.1254 | 603s |
| **Curated SFT (v1, naive top-DEITA)** | 1,000 | 56.00% (579) | **+9.58%** (+99) | 84.14% | 0.1388 | 232s |

*All 1,034/1,034 Spider Dev gold SQL queries executed cleanly (`gold_ok=1034`). Generation used **only** `premai-io/spider` `type == "original"` train databases (`138` DBs with DDL ≤ 6k chars; **0 database overlap** with the 20 dev DBs), with `--no-include-seeds` (zero Spider gold SQLs copied into training).*

### Key Empirical Finding: Why Naive DEITA (`Q × C`) Lost `-2.99%` to Raw-1,000
1. **100% synthetic distillation gave `+12.6%` to `+13.4%` execution accuracy** (`46.42% → 59.77%`) and `+11.8%` valid SQL (`73.79% → 85.59%`) on 20 completely unseen databases, while scaling raw data `2.6×` (`1,000 → 2,600`) yielded only `+0.78%` (+8 queries).
2. **Error-slice diagnosis caught a textbook curation distribution shift:** Stage 6 sorted the `1,610` verified prompts strictly by `deita_score = quality × complexity` descending and took the top `1,112`, discarding the `498` simplest verified queries. That pushed `Curated-1,000` to **`68.6%` `JOIN` queries** (median complexity `2.40`) vs. **`56.4%`** in `Raw-1,000` (`2.10`) and **`39.5%`** in Spider Dev gold (`1.50`).
3. **100% of the `-31` query gap came from `Easy` single-table queries** (`385/589` vs. `416/589`), where `Curated-1,000` over-predicted `JOIN`s (`45.3%` of predictions vs. `31.8%` for `Raw-1,000`):

| Model | Easy (`AST ≤ 1.6`, `n=589`) | Medium (`1.6–2.6`, `n=404`) | Hard (`> 2.6`, `n=41`) | Pred `JOIN` Rate |
| :--- | :---: | :---: | :---: | :---: |
| **Base (0-shot)** | 53.0% (312) | 41.3% (167) | 2.4% (1) | — |
| **Raw SFT (1,000)** | **70.6%** (416) | 46.8% (189) | **12.2%** (5) | 31.8% |
| **Raw SFT (All 2,600)** | 68.8% (405) | **52.0%** (210) | 7.3% (3) | — |
| **Curated SFT v1 (1,000)** | 65.4% (385) | **47.0%** (190) | 9.8% (4) | **45.3%** *(over-joins)* |
| *Spider Dev Gold (reference)* | *57.0% of benchmark* | *39.1% of benchmark* | *4.0% of benchmark* | *39.5%* |

| Question (`Spider Dev`) | `Raw-1,000` (Correct) | `Curated-1,000 v1` (Over-joined) |
| :--- | :--- | :--- |
| *What are all the song names by singers who are older than average?* (`concert_singer`) | `SELECT Song_Name FROM singer WHERE Age > (SELECT AVG(Age) FROM singer)` ✅ | `SELECT s.Song_Name FROM singer s JOIN singer_in_concert sic ON s.Singer_ID = sic.Singer_ID WHERE ...` ❌ *(unnecessary JOIN)* |
| *What is the name and nation of the singer who have a song having 'Hey' in its name?* (`concert_singer`) | `SELECT Name, Country FROM singer WHERE Song_Name LIKE '%Hey%'` ✅ | `... FROM singer s JOIN singer_in_concert sic ... JOIN concert c ... WHERE c.concert_Name LIKE '%Hey%'` ❌ *(3-table JOIN)* |

4. **Second curation lever spotted in Stage 5:** `allow_empty_result=false` dropped **`2,317`** candidate rows (`62%` of all Stage 5 drops) — mostly valid filter queries whose synthetic literal had 0 matching rows in Spider's small databases.
5. **Closed-loop Round 2 fix (next step, zero LLM regeneration needed):** Replace greedy top-`Q × C` truncation with **complexity-stratified diversity sampling** (matching target Easy/Medium/Hard ratios) and allow unanimous `empty_result` consensus on `05_decontaminated.parquet`.

---

## Real 6-Stage Curation Funnel (`spider_v1`)

![6-Stage Curation Funnel](assets/funnel_chart.png)

| Stage | In | Out | Dropped | % of Raw | Top Drop Reasons |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `0_generate` | 10,400 | 10,400 | 0 | 100.0% | `2,600` prompts × `4` candidates (`138` Spider train DBs) |
| `1_heuristics` | 10,400 | 10,367 | 33 | 99.7% | `sql_syntax_error`: 16, `multi_or_empty_statement`: 9, `truncated_length`: 7 |
| `2_pii_safety` | 10,367 | 10,367 | 0 | 99.7% | **`20` rows PII-redacted** (`email`: 12, `phone`: 8) |
| `3_dedup` *(prompt-level)* | 10,367 | 9,716 | 651 | 93.4% | **`163` prompts:** `semantic_duplicate`: 162, `exact_duplicate`: 1 |
| `4_decontaminate` *(prompt-level)* | 9,716 | 9,656 | 60 | 92.8% | **`15` prompts:** `semantic_benchmark_leak`: 15 *(vs. 1,059 eval items)* |
| `5_verify_score` | 9,656 | 5,931 | 3,725 | 57.0% | `empty_result`: 2,317, `exec_error`: 637, `disagreed_with_consensus`: 335, `consensus_tie`: 272, `below_min_consensus`: 164 |
| `6_sample_split` *(unique prompts)* | 1,610 | 1,112 | 498 | 10.7% | **`1,001` SFT train / `111` val · `259` DPO train / `30` val · `1,112` RLVR** |

![Curated Schema & Pass-Rate Distribution](assets/distribution_chart.png)

*(Full dataset card & raw metrics: [results/spider_v1/DATASET_CARD.md](results/spider_v1/DATASET_CARD.md), [results/spider_v1/funnel_metrics.json](results/spider_v1/funnel_metrics.json), [results/spider_v1/lineage_manifest.json](results/spider_v1/lineage_manifest.json).)*

---

## Architecture (Closed-Loop Data Factory)

```mermaid
flowchart TD
    A["Seeds & Grounding Corpus<br/>5 DuckDB Schemas or 138 Spider SQLite DBs"] --> B["Prompt Expansion (LLM Call #1)<br/>Taxonomy × Personas × Evol-Instruct"]
    B --> C["Batched Generation Engine (LLM Call #2)<br/>Async OpenAI-Compatible Client + SQLite Cache + Budget Cap"]
    C --> D["Stage 1: Format & Heuristic Filters<br/>sqlglot AST, Read-Only Guard, Length, Repetition, Slop"]
    D --> E["Stage 2: Safety & PII Scrubbing<br/>Regex / Optional Presidio + Toxicity Filter"]
    E --> F["Stage 3: 3-Layer Prompt-Level Dedup<br/>Exact SHA-256 → MinHash LSH → SemDeDup (Cosine)"]
    F --> G["Stage 4: Benchmark Decontamination<br/>10-gram + Embedding Check vs. Held-Out Eval"]
    G --> H["Stage 5: Verification & Scoring<br/>Sandboxed DuckDB/SQLite Exec Consensus + DEITA (Q × C)"]
    H --> I["Stage 6: Diversity Sampling & Splitting<br/>Grouped Train/Val → SFT / DPO / RLVR Parquet"]
    I --> J["Lineage Manifest + DATASET_CARD.md<br/>funnel_metrics.json + PNG Charts"]
    I --> K["Downstream Data Ablation<br/>Base vs. Raw-SFT vs. Curated-SFT (LoRA)"]
    K -->|"Failure Logs & Slice Analysis"| A
```

---

## Repository Structure

```text
synthforge-sql/
├── README.md
├── pyproject.toml
├── launch_hf_ablation.ps1        # Single-command HF Jobs launcher (supports -SkipGen & -DryRun)
├── scripts/
│   └── run_hf_job.sh             # Resumable end-to-end Linux job (vLLM + curation + 4-way ablation)
├── configs/
│   ├── pipeline.yaml             # All tunable hyperparameters & backend settings
│   ├── taxonomy.yaml             # 6 SQL topics × 3 difficulties × 5 Evol-Instruct rules
│   ├── personas.yaml             # 5 realistic user personas
│   ├── seeds.yaml                # 15 starter (schema, question, gold_sql) examples (DuckDB mode)
│   └── heldout_eval.yaml         # 25 hand-verified eval pairs (5 per DuckDB schema)
├── src/
│   ├── config.py                 # Pydantic config models & YAML loaders
│   ├── schemas.py                # 5 populated DuckDB DBs + optional Spider SQLite registry
│   ├── spider_data.py            # Zero-overlap Spider loader (premai-io/spider) + DDL extractor
│   ├── io_utils.py               # Parquet, JSON, JSONL, hashing & normalization helpers
│   ├── embeddings.py             # Shared TF-IDF (CPU) / sentence-transformers (dense) embeddings
│   ├── llm_client.py             # Async OpenAI-compatible client + SQLite cache + retries + budget cap
│   ├── stage0_generate.py        # Schema-grouped prompt expansion + N-candidate SQL generation
│   ├── stage1_heuristics.py      # AST syntax (catches SqlglotError/TokenError), read-only guard, heuristics
│   ├── stage2_pii_safety.py      # PII redaction (regex / optional Presidio) & safety filter
│   ├── stage3_dedup.py           # Exact SHA-256 -> MinHash LSH -> SemDeDup
│   ├── stage4_decontaminate.py   # n-gram + embedding decontamination vs. held-out eval
│   ├── stage5_verify_score.py    # DuckDB / read-only SQLite (with timeout & Latin-1 guard) consensus + DEITA
│   ├── stage6_sample_split.py    # Diversity selection + grouped SFT / DPO / RLVR splits
│   ├── report.py                 # Lineage manifest, funnel metrics, DATASET_CARD.md & charts
│   ├── run_pipeline.py           # Main CLI runner (Stage 0 -> Stage 6 -> Report)
│   ├── train_ablation.py         # Minimal LoRA SFT script (prompt-masked -100, grad checkpointing)
│   ├── eval_sql.py               # Length-sorted batched execution-accuracy evaluator + failure logs
│   └── plot_ablation.py          # Side-by-side Execution Accuracy & Valid SQL Rate plotter
├── assets/                       # Real spider_v1 funnel, distribution & ablation PNG charts
├── results/spider_v1/            # Verified spider_v1 Dataset Card, funnel JSON, lineage & train metrics
└── tests/
    └── test_pipeline.py          # 11 offline unit & end-to-end tests (incl. all 40 DuckDB SQLs & SQLite)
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

### 2. Run unit tests & `$0` offline smoke test
```bash
pytest -v
python -m src.run_pipeline --config configs/pipeline.yaml --run-name smoke_v1
```

### 3. Reproduce the full Spider run on Hugging Face Jobs (or any GPU)
```powershell
# Full generation + curation + 4-way ablation (~42 min on a100-large, ~$1.75)
.\launch_hf_ablation.ps1 -Flavor a100-large -Timeout 60m

# Resume only missing ablation evaluations from an already-uploaded HF dataset
.\launch_hf_ablation.ps1 -SkipGen -Timeout 45m
```
