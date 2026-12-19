"""Unit and end-to-end tests for SynthForge-SQL (runs 100% offline in a few seconds)."""

import asyncio
import json
import sqlite3
from pathlib import Path

from src.config import (
    DecontaminationConfig,
    DedupConfig,
    HeuristicsConfig,
    LLMConfig,
    PIISafetyConfig,
    PipelineConfig,
    SamplingConfig,
    VerificationConfig,
    load_yaml,
)
from src.eval_sql import evaluate_predictions
from src.llm_client import LLMClient
from src.stage0_generate import extract_sql, run_stage0
from src.stage1_heuristics import is_safe_readonly_select, run_stage1
from src.stage2_pii_safety import run_stage2
from src.stage3_dedup import run_stage3
from src.stage4_decontaminate import run_stage4
from src.stage5_verify_score import execute_sql, run_stage5, score_sql_complexity
from src.stage6_sample_split import run_stage6
from src.spider_data import extract_sqlite_ddl, load_spider_splits

ROOT = Path(__file__).resolve().parent.parent


def test_all_seed_and_heldout_sql_execute_cleanly():
    seeds = load_yaml(ROOT / "configs/seeds.yaml")["seeds"]
    heldout = load_yaml(ROOT / "configs/heldout_eval.yaml")["examples"]

    for item in seeds + heldout:
        safe, reason = is_safe_readonly_select(item["gold_sql"])
        assert safe, f"{item} failed safety check: {reason}"
        res = execute_sql(item["schema"], item["gold_sql"])
        assert res["ok"], f"{item} failed DuckDB exec: {res['error']}"
        assert res["num_rows"] > 0, f"{item} returned 0 rows"


def test_stage1_blocks_unsafe_and_broken_sql():
    rows = [
        {"question": "What is the total revenue?", "sql": "SELECT SUM(amount) FROM orders", "finish_reason": "stop"},
        {"question": "Drop the entire orders table now", "sql": "DROP TABLE orders", "finish_reason": "stop"},
        {"question": "Delete the first row from orders", "sql": "DELETE FROM orders WHERE order_id = 1", "finish_reason": "stop"},
        {"question": "Run two SQL statements together", "sql": "SELECT 1 FROM orders; DROP TABLE orders", "finish_reason": "stop"},
        {"question": "Truncated SQL output example", "sql": "SELECT SUM(amount) FROM orders WHERE", "finish_reason": "length"},
        {"question": "Looping SQL output example", "sql": "SELECT " + " ".join(["a,"] * 16) + " a FROM orders", "finish_reason": "stop"},
    ]
    kept, metrics = run_stage1(rows, HeuristicsConfig())
    assert len(kept) == 1
    assert metrics["drop_reasons"]["not_select_query"] >= 1
    assert metrics["drop_reasons"]["multi_or_empty_statement"] == 1
    assert metrics["drop_reasons"]["truncated_length"] == 1
    assert metrics["drop_reasons"]["repetition_loop"] == 1


def test_stage2_redacts_pii_and_drops_toxic():
    rows = [
        {"question": "Email results to ada@example.com or call 9876543210", "sql": "SELECT 1"},
        {"question": "List idiot customers who refunded", "sql": "SELECT 1"},
        {"question": "Key sk-abc1234567890xyz leaked", "sql": "SELECT 1"},
    ]
    kept, metrics = run_stage2(rows, PIISafetyConfig(redact_pii=True))
    assert len(kept) == 2
    assert "<EMAIL>" in kept[0]["question"]
    assert "<PHONE>" in kept[0]["question"]
    assert "<API_KEY>" in kept[1]["question"]
    assert metrics["drop_reasons"]["toxic_or_abusive"] == 1


def test_stage3_dedup_keeps_all_candidates_of_winning_prompt():
    rows = [
        # Two candidates for winning seed prompt
        {"prompt_id": "p_seed", "source": "seed", "schema": "ecommerce", "question": "Total revenue from completed orders?"},
        {"prompt_id": "p_seed", "source": "seed", "schema": "ecommerce", "question": "Total revenue from completed orders?"},
        # Exact duplicate expanded prompt -> dropped
        {"prompt_id": "p_dup", "source": "expanded", "schema": "ecommerce", "question": "total revenue from completed orders"},
        # Distinct prompt -> kept
        {"prompt_id": "p_other", "source": "expanded", "schema": "hr", "question": "Average salary per department?"},
    ]
    kept, metrics = run_stage3(rows, DedupConfig(embedding_backend="tfidf"))
    kept_pids = {r["prompt_id"] for r in kept}
    assert kept_pids == {"p_seed", "p_other"}
    assert len([r for r in kept if r["prompt_id"] == "p_seed"]) == 2
    assert metrics["drop_reasons"]["exact_duplicate"] == 1


def test_stage4_decontaminates_exact_and_ngram_leak():
    heldout = [
        {"id": "h1", "question": "Return the names and cities of all customers who signed up in 2025 ordered by name"}
    ]
    rows = [
        {"prompt_id": "leak", "question": "Return the names and cities of all customers who signed up in 2025, ordered by name."},
        {"prompt_id": "clean", "question": "Count total active SaaS subscriptions by plan."},
    ]
    kept, metrics = run_stage4(rows, heldout, DecontaminationConfig(ngram_size=8), DedupConfig())
    assert [r["prompt_id"] for r in kept] == ["clean"]
    assert metrics["dropped_prompts"] == 1


def test_stage5_consensus_and_tie_handling():
    rows = [
        # Prompt A: 2 agree on completed SUM (700), 1 gives all SUM (870) -> strict majority passes!
        {"prompt_id": "a", "schema": "ecommerce", "question": "Completed sum", "gold_sql": "", "sql": "SELECT SUM(amount) FROM orders WHERE status = 'completed'"},
        {"prompt_id": "a", "schema": "ecommerce", "question": "Completed sum", "gold_sql": "", "sql": "SELECT COALESCE(SUM(amount), 0) FROM orders WHERE status = 'completed'"},
        {"prompt_id": "a", "schema": "ecommerce", "question": "Completed sum", "gold_sql": "", "sql": "SELECT SUM(amount) FROM orders"},
        # Prompt B: 2-vs-2 tie -> dropped as consensus_tie!
        {"prompt_id": "b", "schema": "ecommerce", "question": "Ambiguous", "gold_sql": "", "sql": "SELECT 1"},
        {"prompt_id": "b", "schema": "ecommerce", "question": "Ambiguous", "gold_sql": "", "sql": "SELECT 1"},
        {"prompt_id": "b", "schema": "ecommerce", "question": "Ambiguous", "gold_sql": "", "sql": "SELECT 2"},
        {"prompt_id": "b", "schema": "ecommerce", "question": "Ambiguous", "gold_sql": "", "sql": "SELECT 2"},
    ]
    annotated, metrics = run_stage5(rows, VerificationConfig(min_consensus=2))
    a_pass = [r for r in annotated if r["prompt_id"] == "a" and r["verified_passed"]]
    a_fail = [r for r in annotated if r["prompt_id"] == "a" and not r["verified_passed"]]
    b_pass = [r for r in annotated if r["prompt_id"] == "b" and r["verified_passed"]]
    assert len(a_pass) == 2
    assert len(a_fail) == 1 and a_fail[0]["failure_reason"] == "disagreed_with_consensus"
    assert len(b_pass) == 0
    assert metrics["drop_reasons"]["consensus_tie"] == 4


def test_stage5_complexity_orders_harder_queries_higher():
    simple = score_sql_complexity("SELECT name FROM students")
    hard = score_sql_complexity(
        "WITH r AS (SELECT c.title, ROW_NUMBER() OVER (PARTITION BY c.course_id ORDER BY e.score DESC) rn "
        "FROM courses c JOIN exams e ON c.course_id = e.course_id WHERE e.score IS NOT NULL) "
        "SELECT title FROM r WHERE rn = 1"
    )
    assert hard > simple


def test_llm_cache_hits_on_repeat(tmp_path: Path):
    cache_file = tmp_path / "cache.sqlite"
    jobs = [
        {"model": "m", "temperature": 0.7, "sample_idx": 0, "messages": [{"role": "user", "content": "hi"}], "mock_response": ("one", "stop")},
        {"model": "m", "temperature": 0.7, "sample_idx": 1, "messages": [{"role": "user", "content": "hi"}], "mock_response": ("two", "stop")},
    ]
    c1 = LLMClient(LLMConfig(backend="mock"), cache_file)
    r1 = asyncio.run(c1.complete_many(jobs))
    assert [r["text"] for r in r1] == ["one", "two"]  # sample_idx keeps them distinct
    assert c1.stats["cache_hits"] == 0
    c1.close()

    c2 = LLMClient(LLMConfig(backend="mock"), cache_file)
    r2 = asyncio.run(c2.complete_many(jobs))
    assert [r["text"] for r in r2] == ["one", "two"]
    assert c2.stats["cache_hits"] == 2
    c2.close()


def test_end_to_end_mock_pipeline_and_no_train_val_leak(tmp_path: Path):
    cfg = PipelineConfig(cache_path=str(tmp_path / "cache.sqlite"))
    cfg.generation.num_prompts = 23
    cfg.generation.candidates_per_prompt = 4
    seeds = load_yaml(ROOT / "configs/seeds.yaml")["seeds"]
    taxonomy = load_yaml(ROOT / "configs/taxonomy.yaml")
    personas = load_yaml(ROOT / "configs/personas.yaml")["personas"]
    heldout = load_yaml(ROOT / "configs/heldout_eval.yaml")["examples"]

    client = LLMClient(cfg.llm, cfg.cache_path)
    _, raw, _ = run_stage0(cfg, seeds, taxonomy, personas, client)
    client.close()

    s1, m1 = run_stage1(raw, cfg.heuristics)
    s2, m2 = run_stage2(s1, cfg.pii_safety)
    s3, m3 = run_stage3(s2, cfg.dedup)
    s4, m4 = run_stage4(s3, heldout, cfg.decontamination, cfg.dedup)
    s5, m5 = run_stage5(s4, cfg.verification)
    splits, m6 = run_stage6(s5, SamplingConfig(target_sft_size=100), cfg.dedup, seed=42)

    assert m1["dropped_rows"] > 0
    assert m2["dropped_rows"] > 0 and m2["pii_redacted_rows"] > 0
    assert m3["dropped_prompts"] > 0
    assert m4["dropped_prompts"] > 0
    assert m5["passed_rows"] > 0 and m5["failed_rows"] > 0
    assert m6["sft_train"] > 0 and m6["sft_val"] > 0
    assert (m6["dpo_train"] + m6["dpo_val"]) > 0

    train_pids = {r["prompt_id"] for r in splits["sft_train"]}
    val_pids = {r["prompt_id"] for r in splits["sft_val"]}
    assert train_pids.isdisjoint(val_pids)


def test_extract_sql_and_eval_helper():
    assert extract_sql("```sql\nSELECT 1;\n```") == "SELECT 1"
    heldout = load_yaml(ROOT / "configs/heldout_eval.yaml")["examples"][:2]
    report = evaluate_predictions(heldout, [heldout[0]["gold_sql"], "SELECT 999999"])
    assert report["execution_accuracy"] == 0.5
    assert len(report["failures"]) == 1


def test_sqlite_spider_loader_and_readonly_execution(tmp_path: Path):
    db_root = tmp_path / "database"
    for name, val in [("train_db", b"Caf\xe9"), ("dev_db", b"Tea")]:
        folder = db_root / name
        folder.mkdir(parents=True)
        con = sqlite3.connect(folder / f"{name}.sqlite")
        con.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, label TEXT, qty INTEGER)")
        con.execute("INSERT INTO items VALUES (1, ?, 10)", (val,))
        con.commit()
        con.close()

    # Include 'dk' row that uses dev_db — loader must keep ONLY 'original' and drop dev_db overlap!
    (tmp_path / "train.json").write_text(
        json.dumps([
            {"type": "original", "db_id": "train_db", "question": "List labels", "query": "SELECT label FROM items"},
            {"type": "dk", "db_id": "dev_db", "question": "Leak row", "query": "SELECT label FROM items"},
            {"type": "original", "db_id": "dev_db", "question": "Accidental overlap", "query": "SELECT label FROM items"},
        ]),
        encoding="utf-8",
    )
    (tmp_path / "validation.json").write_text(
        json.dumps([{"db_id": "dev_db", "question": "Count items", "query": "SELECT COUNT(*) FROM items"}]),
        encoding="utf-8",
    )

    ddl = extract_sqlite_ddl(db_root / "train_db" / "train_db.sqlite")
    assert "CREATE TABLE items" in ddl

    seeds, heldout = load_spider_splits(tmp_path, seed=42)
    assert [s["schema"] for s in seeds] == ["train_db"]
    assert [h["schema"] for h in heldout] == ["dev_db"]

    # Non-UTF-8 Latin-1 bytes decode safely without raising OperationalError.
    res = execute_sql("train_db", "SELECT label, qty FROM items", dialect="sqlite")
    assert res["ok"] and res["num_rows"] == 1

    # INTERSECT / EXCEPT are allowed as read-only SQLite queries.
    ok, _ = is_safe_readonly_select("SELECT id FROM items INTERSECT SELECT id FROM items", dialect="sqlite")
    assert ok

    # Unclosed backtick triggers sqlglot TokenError; must return False instead of crashing!
    ok_bad, reason = is_safe_readonly_select("SELECT `unclosed FROM items WHERE x = 'abc", dialect="sqlite")
    assert not ok_bad and reason == "sql_syntax_error"
    assert extract_sql("```sql\nSELECT 1 FROM items") == "SELECT 1 FROM items"


def test_stage6_stratified_prevents_hard_only_skew():
    easy_qs = [
        "Count active shoppers in Bengaluru",
        "List product names in Lighting category",
        "Show earliest customer signup date",
        "Find minimum unit price in catalog",
        "Count cancelled orders last month",
        "Show distinct customer cities",
    ]
    hard_qs = [
        "Rank department engineers by total bonus",
        "Find managers whose direct reports outearn peers",
        "Compare active project budgets across teams",
        "Compute salary percentile within each division",
        "List departments with zero active projects",
        "Identify top paid employee per office",
    ]
    rows = []
    # 6 easy verified prompts + 6 hard verified prompts, target=6 with 50/50 ratios -> must pick 3 easy + 3 hard!
    for i, (eq, hq) in enumerate(zip(easy_qs, hard_qs)):
        rows.append({
            "prompt_id": f"e{i}", "candidate_idx": 0, "schema": "ecommerce",
            "topic": "t", "difficulty": "easy", "difficulty_bucket": "easy_all_pass",
            "source": "expanded", "question": eq,
            "sql": f"SELECT COUNT(*) FROM customers WHERE customer_id = {i}",
            "verified_passed": True, "failure_reason": "", "pass_rate": 1.0,
            "quality_score": 4.8, "complexity_score": 1.4, "deita_score": 6.72,
            "result_signature": f"se{i}",
        })
        rows.append({
            "prompt_id": f"h{i}", "candidate_idx": 0, "schema": "hr",
            "topic": "t", "difficulty": "hard", "difficulty_bucket": "sweet_spot",
            "source": "expanded", "question": hq,
            "sql": f"SELECT e.emp_name FROM employees e JOIN salaries s ON e.emp_id = s.emp_id WHERE e.emp_id = {i}",
            "verified_passed": True, "failure_reason": "", "pass_rate": 0.75,
            "quality_score": 4.75, "complexity_score": 3.5, "deita_score": 16.6,
            "result_signature": f"sh{i}",
        })

    splits, metrics = run_stage6(
        rows,
        SamplingConfig(target_sft_size=6, selection_strategy="stratified", val_ratio=0.0, diversity_max_cosine=0.95),
        DedupConfig(embedding_backend="tfidf"),
        bucket_ratios={"easy": 0.5, "medium": 0.0, "hard": 0.5},
    )
    picked_easy = sum(1 for r in splits["sft_train"] if r["prompt_id"].startswith("e"))
    picked_hard = sum(1 for r in splits["sft_train"] if r["prompt_id"].startswith("h"))
    assert metrics["selection_strategy"] == "stratified"
    assert picked_easy == 3 and picked_hard == 3

