# Dataset Card — `SynthForge-SQL` (`spider_v1`)

- **Created (UTC):** `2026-12-18T17:49:36.822857+00:00`
- **Git SHA / Config Hash:** `08642d6` / `a4c6620c8fa3ba06`
- **Backend / Teacher:** `openai_compatible` / `Qwen/Qwen2.5-Coder-14B-Instruct`
- **Embedding Backend:** `sentence-transformers`

## 1. Final Dataset Splits
| Split | Rows | File |
| :--- | ---: | :--- |
| SFT Train | 1001 | `07_curated_sft_train.parquet` (+ `.jsonl`) |
| SFT Val | 111 | `07_curated_sft_val.parquet` (+ `.jsonl`) |
| DPO Train | 259 | `07_curated_dpo_train.parquet` (+ `.jsonl`) |
| DPO Val | 30 | `07_curated_dpo_val.parquet` (+ `.jsonl`) |
| RLVR Prompts | 1112 | `07_curated_rlvr.parquet` |

## 2. 6-Stage Curation Funnel
| Stage | In | Out | Dropped | % of Raw | Top Drop Reasons |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `0_generate` | 10400 | 10400 | 0 | 100.0% | — |
| `1_heuristics` | 10400 | 10367 | 33 | 99.7% | `sql_syntax_error`: 16, `multi_or_empty_statement`: 9, `truncated_length`: 7 |
| `2_pii_safety` | 10367 | 10367 | 0 | 99.7% | — |
| `3_dedup` | 10367 | 9716 | 651 | 93.4% | `semantic_duplicate`: 162, `exact_duplicate`: 1 |
| `4_decontaminate` | 9716 | 9656 | 60 | 92.8% | `semantic_benchmark_leak`: 15 |
| `5_verify_score` | 9656 | 5931 | 3725 | 57.0% | `empty_result`: 2317, `exec_error`: 637, `disagreed_with_consensus`: 335 |
| `6_sample_split` | 1610 | 1112 | 498 | 10.7% | — |

*(Note: Stage 6 selects 1 best verified SQL per unique prompt, so the count drops from total passing candidates to unique diverse prompts.)*

![Curation Funnel](funnel_chart.png)

## 3. Quality, Safety, Diversity & Decontamination Audit
- **PII Redacted Rows (Stage 2):** `20` (entities: `{'email': 12, 'phone': 8}`)
- **Decontamination Hits (Stage 4):** `15` prompts removed against `1059` held-out eval items (`{'semantic_benchmark_leak': 15}`)
- **Question Diversity:** Distinct-2 = `0.4005`, Distinct-4 = `0.7971`
- **SQL Length (chars) p50 / p90 / p99:** `190` / `344` / `539`
- **DPO Pairs Created:** `289`

![Distribution](distribution_chart.png)

## 4. Cost & Caching
- **Total LLM Requests:** `13000` (`0` cache hits, `13000` new calls)
- **Tokens (In / Out):** `5619019` / `726721`
- **Estimated API Cost:** `$0.0000` (`$0.000000` per curated SFT example)
