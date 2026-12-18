"""Stage 1: Format, AST Syntax & Heuristic Filters (~$0, milliseconds).

Drops obviously broken, truncated, repetitive, boilerplate, or non-read-only
SQL candidates BEFORE we spend compute on embeddings or execution.
"""

from collections import Counter

import sqlglot
from sqlglot import exp

from src.config import HeuristicsConfig

SLOP_PHRASES = (
    "as an ai language model",
    "i cannot fulfill",
    "here is your synthetic",
    "here is a synthetic",
    "i am unable to",
)

# Any query containing one of these AST nodes can modify state or access host files.
FORBIDDEN_AST_TYPES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Copy,
    exp.Command,
    exp.Pragma,
)


def is_safe_readonly_select(sql: str, dialect: str = "duckdb") -> tuple[bool, str]:
    """Parse SQL with sqlglot and allow ONLY a single read-only query (SELECT/UNION/INTERSECT/EXCEPT)."""
    try:
        statements = sqlglot.parse(sql, read=dialect)
    except (sqlglot.errors.SqlglotError, ValueError, IndexError):
        return False, "sql_syntax_error"

    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        return False, "multi_or_empty_statement"

    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        return False, "not_select_query"

    for node_type in FORBIDDEN_AST_TYPES:
        if tree.find(node_type) is not None:
            return False, "unsafe_write_or_command"

    return True, "ok"


def distinct_ngram_ratio(text: str, n: int = 4) -> float:
    """Measure lexical variety; low values catch degeneration loops ('a, a, a, a')."""
    tokens = text.lower().split()
    if len(tokens) < n:
        return 1.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(ngrams)) / len(ngrams)


def run_stage1(rows: list[dict], cfg: HeuristicsConfig, dialect: str = "duckdb") -> tuple[list[dict], dict]:
    """Filter out malformed or low-signal candidate rows."""
    kept: list[dict] = []
    reasons: Counter[str] = Counter()

    for row in rows:
        q = (row.get("question") or "").strip()
        sql = (row.get("sql") or "").strip()
        raw = (row.get("raw_response") or "").lower()
        finish = row.get("finish_reason", "stop")

        if finish == "length":
            reasons["truncated_length"] += 1
            continue
        if finish == "error" or not sql:
            reasons["empty_or_api_error"] += 1
            continue
        if len(q) < cfg.min_question_chars:
            reasons["question_too_short"] += 1
            continue
        if len(sql) < cfg.min_sql_chars or len(sql) > cfg.max_sql_chars:
            reasons["sql_length_out_of_bounds"] += 1
            continue
        if any(phrase in raw or phrase in q.lower() for phrase in SLOP_PHRASES):
            reasons["boilerplate_or_refusal"] += 1
            continue
        if distinct_ngram_ratio(sql, n=4) < cfg.min_distinct_4gram_ratio:
            reasons["repetition_loop"] += 1
            continue

        ok, ast_reason = is_safe_readonly_select(sql, dialect=dialect)
        if not ok:
            reasons[ast_reason] += 1
            continue

        kept.append(row)

    metrics = {
        "stage": "1_heuristics",
        "input_rows": len(rows),
        "output_rows": len(kept),
        "dropped_rows": len(rows) - len(kept),
        "drop_reasons": dict(reasons.most_common()),
    }
    return kept, metrics
