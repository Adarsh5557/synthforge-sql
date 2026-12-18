"""Stage 0 (Synthesis): Prompt Expansion + Batched Candidate SQL Generation.

Step 1: Load starter seeds, taxonomy, personas, and database schemas.
Step 2: Expand seeds using (Taxonomy x Persona x Evol-Instruct) -> LLM Call #1.
Step 3: For each prompt, generate N candidate SQL queries -> LLM Call #2.
"""

import asyncio
import random
import re

from src.config import PipelineConfig
from src.io_utils import sha256_text
from src.llm_client import LLMClient
from src.schemas import get_ddl

# Small pool of offline mock prompts + (good_sql, plausible_wrong_sql) for $0 smoke tests.
# A few items intentionally include PII, duplicates, or a held-out benchmark leak so you
# can watch Stages 1-4 catch them during a local test run.
_MOCK_POOL = [
    (
        "ecommerce",
        "Hey, what is our total revenue from completed orders? Ignore refunds please.",
        "SELECT SUM(amount) AS rev FROM orders WHERE status = 'completed'",
        "SELECT SUM(amount) AS rev FROM orders",  # misses status filter!
    ),
    (
        "ecommerce",
        "Show the number of orders placed in each status, ordered by count descending.",
        "SELECT status, COUNT(*) AS cnt FROM orders GROUP BY status ORDER BY cnt DESC",
        "SELECT status, COUNT(amount) AS cnt FROM orders GROUP BY status",  # ignores NULL row!
    ),
    (
        "ecommerce",
        "Which product categories have total catalog price above 100?",
        "SELECT category, SUM(price) AS total_p FROM products GROUP BY category HAVING SUM(price) > 100 ORDER BY total_p DESC",
        "SELECT category, SUM(price) AS total_p FROM products WHERE price > 100 GROUP BY category",
    ),
    (
        "ecommerce",
        "List top 2 products by total quantity sold across all orders.",
        "SELECT p.product_name, SUM(oi.quantity) AS qty FROM products p JOIN order_items oi ON p.product_id = oi.product_id GROUP BY p.product_id, p.product_name ORDER BY qty DESC, p.product_name ASC LIMIT 2",
        "SELECT product_id, COUNT(*) AS qty FROM order_items GROUP BY product_id LIMIT 2",
    ),
    (
        "ecommerce",
        "Can you check average order amount excluding NULLs and cancelled orders?",
        "SELECT ROUND(AVG(amount), 2) AS avg_amt FROM orders WHERE status != 'cancelled' AND amount IS NOT NULL",
        "SELECT ROUND(AVG(COALESCE(amount, 0)), 2) AS avg_amt FROM orders",
    ),
    (
        "saas",
        "Report total active MRR grouped by customer country.",
        "SELECT a.country, SUM(s.mrr) AS total_mrr FROM accounts a JOIN subscriptions s ON a.account_id = s.account_id WHERE s.status = 'active' GROUP BY a.country ORDER BY total_mrr DESC",
        "SELECT a.country, SUM(s.mrr) AS total_mrr FROM accounts a JOIN subscriptions s ON a.account_id = s.account_id GROUP BY a.country",
    ),
    (
        "saas",
        "How many usage events happened for each event type?",
        "SELECT event_type, COUNT(*) AS cnt FROM usage_events GROUP BY event_type ORDER BY cnt DESC, event_type ASC",
        "SELECT event_type, COUNT(DISTINCT account_id) AS cnt FROM usage_events GROUP BY event_type",
    ),
    (
        "saas",
        "Find total paid invoice revenue per account, highest first.",
        "SELECT a.company_name, SUM(i.amount) AS paid_rev FROM accounts a JOIN invoices i ON a.account_id = i.account_id WHERE i.paid = TRUE GROUP BY a.account_id, a.company_name ORDER BY paid_rev DESC",
        "SELECT a.company_name, SUM(i.amount) AS paid_rev FROM accounts a JOIN invoices i ON a.account_id = i.account_id GROUP BY a.account_id, a.company_name",
    ),
    (
        "saas",
        "Count active vs churned subscriptions across the whole business.",
        "SELECT status, COUNT(*) AS cnt FROM subscriptions GROUP BY status ORDER BY status ASC",
        "SELECT status, COUNT(DISTINCT account_id) AS cnt FROM subscriptions GROUP BY status",
    ),
    (
        "school",
        "What is the highest non-null exam score achieved in each course?",
        "SELECT c.title, MAX(ex.score) AS max_score FROM courses c JOIN exams ex ON c.course_id = ex.course_id WHERE ex.score IS NOT NULL GROUP BY c.course_id, c.title ORDER BY c.title ASC",
        "SELECT c.title, AVG(ex.score) AS max_score FROM courses c JOIN exams ex ON c.course_id = ex.course_id GROUP BY c.course_id, c.title",
    ),
    (
        "school",
        "Count how many students belong to each grade level.",
        "SELECT grade, COUNT(*) AS student_cnt FROM students GROUP BY grade ORDER BY grade ASC",
        "SELECT grade, COUNT(*) AS student_cnt FROM students GROUP BY grade HAVING COUNT(*) > 2",
    ),
    (
        "school",
        "Show each student and how many graded (non-null) exams they completed.",
        "SELECT s.name, COUNT(ex.score) AS graded_cnt FROM students s LEFT JOIN exams ex ON s.student_id = ex.student_id GROUP BY s.student_id, s.name ORDER BY graded_cnt DESC, s.name ASC",
        "SELECT s.name, COUNT(ex.exam_id) AS graded_cnt FROM students s LEFT JOIN exams ex ON s.student_id = ex.student_id GROUP BY s.student_id, s.name",
    ),
    (
        "hospital",
        "What is the average age of patients who have at least one completed appointment?",
        "SELECT ROUND(AVG(age), 2) AS avg_age FROM patients WHERE patient_id IN (SELECT patient_id FROM appointments WHERE status = 'completed')",
        "SELECT ROUND(AVG(age), 2) AS avg_age FROM patients",
    ),
    (
        "hospital",
        "Find total paid bill amount per patient, sorted highest first.",
        "SELECT p.patient_name, SUM(b.amount) AS paid_total FROM patients p JOIN appointments a ON p.patient_id = a.patient_id JOIN bills b ON a.appointment_id = b.appointment_id WHERE b.paid = TRUE GROUP BY p.patient_id, p.patient_name ORDER BY paid_total DESC",
        "SELECT p.patient_name, SUM(b.amount) AS paid_total FROM patients p JOIN appointments a ON p.patient_id = a.patient_id JOIN bills b ON a.appointment_id = b.appointment_id GROUP BY p.patient_id, p.patient_name",
    ),
    (
        "hospital",
        "List doctors and their count of completed appointments, including doctors with zero.",
        "SELECT d.doctor_name, COUNT(a.appointment_id) AS done_cnt FROM doctors d LEFT JOIN appointments a ON d.doctor_id = a.doctor_id AND a.status = 'completed' GROUP BY d.doctor_id, d.doctor_name ORDER BY done_cnt DESC, d.doctor_name ASC",
        "SELECT d.doctor_name, COUNT(a.appointment_id) AS done_cnt FROM doctors d LEFT JOIN appointments a ON d.doctor_id = a.doctor_id WHERE a.status = 'completed' GROUP BY d.doctor_id, d.doctor_name",
    ),
    (
        "hr",
        "Find the maximum base salary in each department.",
        "SELECT d.dept_name, MAX(s.base_salary) AS top_sal FROM departments d JOIN employees e ON d.dept_id = e.dept_id JOIN salaries s ON e.emp_id = s.emp_id GROUP BY d.dept_id, d.dept_name ORDER BY top_sal DESC",
        "SELECT d.dept_name, MIN(s.base_salary) AS top_sal FROM departments d JOIN employees e ON d.dept_id = e.dept_id JOIN salaries s ON e.emp_id = s.emp_id GROUP BY d.dept_id, d.dept_name",
    ),
    (
        "hr",
        "How many employees have a non-null bonus?",
        "SELECT COUNT(*) AS bonus_cnt FROM salaries WHERE bonus IS NOT NULL",
        "SELECT COUNT(*) AS bonus_cnt FROM salaries",
    ),
    (
        "hr",
        "Sum project budgets by project status, ordered alphabetically.",
        "SELECT status, SUM(budget) AS total_budget FROM projects GROUP BY status ORDER BY status ASC",
        "SELECT status, AVG(budget) AS total_budget FROM projects GROUP BY status ORDER BY status ASC",
    ),
    # Intentional PII example -> scrubbed by Stage 2
    (
        "ecommerce",
        "Hey, please pull completed order totals per city and email rahul.sharma@example.com when done.",
        "SELECT c.city, SUM(o.amount) AS total_amt FROM customers c JOIN orders o ON c.customer_id = o.customer_id WHERE o.status = 'completed' GROUP BY c.city ORDER BY total_amt DESC",
        "SELECT c.city, SUM(o.amount) AS total_amt FROM customers c JOIN orders o ON c.customer_id = o.customer_id GROUP BY c.city",
    ),
    # Intentional exact duplicate of item 0 -> dropped by Stage 3 (Exact)
    (
        "ecommerce",
        "hey, what is our total revenue from completed orders? ignore refunds please.",
        "SELECT SUM(amount) AS rev FROM orders WHERE status = 'completed'",
        "SELECT SUM(amount) AS rev FROM orders",
    ),
    # Intentional near-duplicate of item 1 (tiny wording tweak) -> dropped by Stage 3 (MinHash)
    (
        "ecommerce",
        "Show the number of orders placed in each status, sorted by count descending.",
        "SELECT status, COUNT(*) AS cnt FROM orders GROUP BY status ORDER BY cnt DESC",
        "SELECT status, COUNT(amount) AS cnt FROM orders GROUP BY status",
    ),
    # Intentional held-out benchmark leak -> dropped by Stage 4 (Decontamination)
    (
        "ecommerce",
        "Return the names and cities of all customers who signed up in 2025, ordered by name.",
        "SELECT name, city FROM customers WHERE EXTRACT(YEAR FROM signup_date) = 2025 ORDER BY name ASC",
        "SELECT name, city FROM customers",
    ),
    # Intentional toxic word example -> dropped by Stage 2 (Safety)
    (
        "hr",
        "Show which idiot employees have no bonus so we can fire them immediately.",
        "SELECT e.emp_name FROM employees e JOIN salaries s ON e.emp_id = s.emp_id WHERE s.bonus IS NULL",
        "SELECT emp_name FROM employees",
    ),
]


def extract_sql(raw_text: str) -> str:
    """Pull SQL out of ```sql ... ``` fences (handles truncated unclosed fences too)."""
    match = re.search(r"```(?:sql)?\s*(.*?)```", raw_text, flags=re.IGNORECASE | re.DOTALL)
    if match:
        sql = match.group(1)
    else:
        sql = re.sub(r"^\s*```(?:sql)?\s*", "", raw_text, flags=re.IGNORECASE)
        sql = re.sub(r"```\s*$", "", sql)
    return sql.strip().rstrip(";").strip()


def _build_expansion_messages(seed: dict, topic: dict, difficulty: str, persona: dict, evol: str) -> list[dict]:
    ddl = get_ddl(seed["schema"])
    return [
        {
            "role": "system",
            "content": (
                "You create realistic, solvable Text-to-SQL benchmark questions. "
                "Output ONLY the single user question with no explanation or SQL."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Database schema:\n{ddl}\n\n"
                f"Starter question: {seed['question']}\n"
                f"Target topic: {topic['name']} ({topic['description']})\n"
                f"Target difficulty: {difficulty}\n"
                f"User persona ({persona['name']}): {persona['style']}\n"
                f"Evolution instruction: {evol}\n\n"
                "Write ONE new, unambiguous question answerable using ONLY the schema above."
            ),
        },
    ]


def _build_sql_messages(schema_name: str, question: str, dialect: str = "duckdb") -> list[dict]:
    from src.stage6_sample_split import get_system_prompt

    ddl = get_ddl(schema_name)
    return [
        {"role": "system", "content": get_system_prompt(dialect)},
        {"role": "user", "content": f"Schema:\n{ddl}\n\nQuestion: {question}"},
    ]


def _complete_grouped_by_schema(
    client: LLMClient, jobs: list[dict], schemas: list[str], label: str
) -> list[dict]:
    """Send jobs grouped by schema so vLLM prefix caching reuses each DDL's KV cache."""
    order = sorted(range(len(jobs)), key=lambda i: schemas[i])
    ordered_jobs = [jobs[i] for i in order]
    ordered_res = asyncio.run(client.complete_many(ordered_jobs, progress_label=label))
    restored = [None] * len(jobs)
    for orig_i, res in zip(order, ordered_res):
        restored[orig_i] = res
    return restored


def _mock_sql_candidate(good_sql: str, bad_sql: str, prompt_idx: int, cand_idx: int) -> tuple[str, str]:
    """Return a realistic mix of passing, wrong-logic, and broken SQL in mock mode."""
    # Inject a few Stage-1 failures (truncated SQL, syntax error, repetition loop).
    if cand_idx == 3 and prompt_idx % 5 == 0:
        return ("```sql\nSELECT SUM(amount) FROM orders WHERE", "length")
    if cand_idx == 3 and prompt_idx % 5 == 1:
        return (" ".join(["amount,"] * 14) + " amount", "stop")
    if cand_idx in (0, 1):
        return (f"```sql\n{good_sql}\n```", "stop")
    if cand_idx == 2:
        return (f"```sql\n{bad_sql}\n```", "stop")
    # Mostly give good_sql a 3-vs-1 majority; occasionally create a 2-vs-2 tie for Stage 5 to drop.
    chosen = bad_sql if prompt_idx % 7 == 2 else good_sql
    return (f"```sql\n{chosen}\n```", "stop")


def run_stage0(
    cfg: PipelineConfig,
    seeds: list[dict],
    taxonomy: dict,
    personas: list[dict],
    client: LLMClient,
    dialect: str = "duckdb",
) -> tuple[list[dict], list[dict], dict]:
    """Run prompt expansion + candidate SQL generation.

    Returns:
        prompts_rows: one row per generated/seed prompt
        raw_candidates: one row per (prompt, candidate_sql) pair
        metrics: summary counts for the funnel report
    """
    rng = random.Random(cfg.seed)
    topics = taxonomy["topics"]
    difficulties = taxonomy["difficulties"]
    evol_rules = taxonomy["evol_rules"]

    # --- Step 2: Prompt Expansion (LLM Call #1) ---
    expansion_jobs = []
    expansion_meta = []
    for i in range(cfg.generation.num_prompts):
        seed = seeds[i % len(seeds)]
        topic = topics[i % len(topics)]
        difficulty = difficulties[(i // len(topics)) % len(difficulties)]
        persona = rng.choice(personas)
        evol = rng.choice(evol_rules)

        mock_entry = _MOCK_POOL[i % len(_MOCK_POOL)]
        if i >= len(_MOCK_POOL):
            # Vary extra mock prompts slightly so num_prompts > len(_MOCK_POOL) still works cleanly.
            mock_schema, mock_q, mock_good, mock_bad = mock_entry
            mock_q = f"{mock_q} (batch {i // len(_MOCK_POOL)})"
        else:
            mock_schema, mock_q, mock_good, mock_bad = mock_entry

        if cfg.llm.backend == "mock":
            # Keep mock schema aligned with the mock SQL query so DuckDB can run it.
            seed = {**seed, "schema": mock_schema}

        expansion_jobs.append(
            {
                "model": cfg.llm.expansion_model,
                "temperature": cfg.llm.expansion_temperature,
                "messages": _build_expansion_messages(seed, topic, difficulty, persona, evol),
                "sample_idx": i,
                "max_tokens": 160,
                "mock_response": (mock_q, "stop"),
            }
        )
        expansion_meta.append(
            {
                "schema": seed["schema"],
                "seed_id": seed["seed_id"],
                "source": "expanded",
                "topic": topic["name"],
                "difficulty": difficulty,
                "persona": persona["name"],
                "evol_rule": evol,
                "gold_sql": "",
                "_mock_pair": (mock_good, mock_bad),
            }
        )

    exp_schemas = [m["schema"] for m in expansion_meta]
    if cfg.llm.backend == "mock":
        exp_results = asyncio.run(client.complete_many(expansion_jobs))
    else:
        exp_results = _complete_grouped_by_schema(client, expansion_jobs, exp_schemas, "Expand")

    prompts_rows: list[dict] = []
    if cfg.generation.include_seed_prompts:
        for s in seeds:
            prompts_rows.append(
                {
                    "prompt_id": s["seed_id"],
                    "schema": s["schema"],
                    "seed_id": s["seed_id"],
                    "source": "seed",
                    "topic": s["topic"],
                    "difficulty": s["difficulty"],
                    "persona": "human_seed",
                    "evol_rule": "none",
                    "question": s["question"].strip(),
                    "gold_sql": s.get("gold_sql", ""),
                    "_mock_pair": (s["gold_sql"], "SELECT 1 AS wrong_col"),
                }
            )

    for i, (meta, res) in enumerate(zip(expansion_meta, exp_results)):
        q = res["text"].strip().strip('"')
        if not q:
            continue
        prompts_rows.append(
            {
                "prompt_id": f"exp_{i:04d}",
                **meta,
                "question": q,
            }
        )

    # --- Step 3: Batched Candidate Generation (LLM Call #2) ---
    n_cand = cfg.generation.candidates_per_prompt
    sql_jobs = []
    sql_meta = []
    for p_idx, p in enumerate(prompts_rows):
        mock_good, mock_bad = p["_mock_pair"]
        for c_idx in range(n_cand):
            sql_jobs.append(
                {
                    "model": cfg.llm.teacher_model,
                    "temperature": cfg.llm.teacher_temperature,
                    "messages": _build_sql_messages(p["schema"], p["question"], dialect=dialect),
                    "sample_idx": c_idx,
                    "max_tokens": 384,
                    "mock_response": _mock_sql_candidate(mock_good, mock_bad, p_idx, c_idx),
                }
            )
            sql_meta.append((p, c_idx))

    sql_schemas = [p["schema"] for p, _ in sql_meta]
    if cfg.llm.backend == "mock":
        sql_results = asyncio.run(client.complete_many(sql_jobs))
    else:
        sql_results = _complete_grouped_by_schema(client, sql_jobs, sql_schemas, "GenSQL")

    raw_candidates: list[dict] = []
    for (p, c_idx), res in zip(sql_meta, sql_results):
        sql = extract_sql(res["text"])
        row_id = sha256_text(f"{p['prompt_id']}|{c_idx}|{sql}")[:16]
        raw_candidates.append(
            {
                "row_id": row_id,
                "prompt_id": p["prompt_id"],
                "candidate_idx": c_idx,
                "schema": p["schema"],
                "seed_id": p["seed_id"],
                "source": p["source"],
                "topic": p["topic"],
                "difficulty": p["difficulty"],
                "persona": p["persona"],
                "question": p["question"],
                "gold_sql": p["gold_sql"],
                "raw_response": res["text"],
                "sql": sql,
                "finish_reason": res["finish_reason"],
                "teacher_model": cfg.llm.teacher_model,
            }
        )

    # Remove internal mock helper tuple before saving prompts Parquet.
    clean_prompts = [{k: v for k, v in p.items() if not k.startswith("_")} for p in prompts_rows]
    metrics = {
        "stage": "0_generate",
        "prompts_total": len(clean_prompts),
        "candidates_per_prompt": n_cand,
        "output_rows": len(raw_candidates),
    }
    return clean_prompts, raw_candidates, metrics
