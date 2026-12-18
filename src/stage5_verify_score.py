"""Stage 5: DuckDB Execution Verification & Quality/Complexity (DEITA) Scoring.

How we verify SQL WITHOUT needing hand-written gold SQL for every new prompt:
  - If a prompt has `gold_sql` (starter seeds), we execute `gold_sql` and compare
    each candidate's normalized result rows directly against it.
  - Otherwise (expanded prompts), we execute all N candidates in a fresh in-memory
    DuckDB database and run STRICT-MAJORITY EXECUTION CONSENSUS:
      * The result set produced by the most candidates (with >= min_consensus votes
        and NO tie for 1st place) is accepted as the verified answer.
      * Candidates that crash OR return a different result are marked `passed=False`
        (they become high-value `rejected` examples for DPO in Stage 6!).

We also compute a transparent, deterministic DEITA-style score:
  deita_score = quality_score * complexity_score
"""

import json
import math
import sqlite3
import time
from collections import Counter, defaultdict
from datetime import date, datetime
from decimal import Decimal

import sqlglot
from sqlglot import exp

from src.config import VerificationConfig
from src.io_utils import sha256_text
from src.schemas import SCHEMAS, create_connection, get_sqlite_path


def _normalize_cell(val) -> object:
    """Convert DuckDB Python values into a canonical JSON-safe representation."""
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, Decimal)):
        # Round floats/decimals to avoid tiny 1e-12 floating-point mismatches.
        return round(float(val), 4)
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return str(val)
        return round(val, 4)
    if isinstance(val, (date, datetime)):
        return val.isoformat()
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace").strip()
    return str(val).strip()


def _has_order_by(sql: str, dialect: str = "duckdb") -> bool:
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
        return tree.args.get("order") is not None
    except Exception:
        return False


def execute_sql(
    schema_name: str,
    sql: str,
    dialect: str = "duckdb",
    timeout_seconds: float = 2.0,
    max_rows: int = 10_000,
) -> dict:
    """Execute a read-only SQL query in DuckDB (built-in) or SQLite (e.g. Spider)."""
    sqlite_path = None if schema_name in SCHEMAS else get_sqlite_path(schema_name)

    if sqlite_path is not None:
        con = sqlite3.connect(f"file:{sqlite_path.as_posix()}?mode=ro", uri=True)
        # Some Spider databases contain Latin-1 bytes; avoid crashing on UTF-8 decode.
        con.text_factory = lambda b: b.decode("utf-8", errors="replace")
        deadline = time.monotonic() + timeout_seconds
        con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
        try:
            cur = con.execute(sql)
            raw_rows = cur.fetchmany(max_rows + 1)
        except Exception as exc:
            return {"ok": False, "error": str(exc).splitlines()[0][:180], "signature": "", "num_rows": 0}
        finally:
            con.close()
    else:
        con = create_connection(schema_name)
        try:
            cur = con.execute(sql)
            raw_rows = cur.fetchmany(max_rows + 1)
        except Exception as exc:
            return {"ok": False, "error": str(exc).splitlines()[0][:180], "signature": "", "num_rows": 0}
        finally:
            con.close()

    if len(raw_rows) > max_rows:
        return {"ok": False, "error": f"too_many_rows (>{max_rows})", "signature": "", "num_rows": 0}

    norm_rows = [[_normalize_cell(c) for c in row] for row in raw_rows]
    # Ignore row order unless the query explicitly specifies ORDER BY.
    if not _has_order_by(sql, dialect=dialect):
        norm_rows.sort(key=lambda r: json.dumps(r, sort_keys=True))

    payload = json.dumps(norm_rows, sort_keys=True)
    return {
        "ok": True,
        "error": "",
        "signature": sha256_text(payload),
        "num_rows": len(norm_rows),
        "preview": payload[:200],
    }


def score_sql_complexity(sql: str, dialect: str = "duckdb") -> float:
    """Compute a transparent 1.0 - 5.0 SQL complexity score from the parsed AST.

    Higher complexity means richer SQL skills (JOINs, GROUP BY, HAVING, CTEs,
    window functions, subqueries, CASE/COALESCE).
    """
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except Exception:
        return 1.0

    score = 1.0
    if tree.find(exp.Where):
        score += 0.4
    joins = list(tree.find_all(exp.Join))
    score += min(len(joins), 3) * 0.6
    if tree.find(exp.Group):
        score += 0.5
    if tree.find(exp.Having):
        score += 0.5
    if tree.find(exp.CTE):
        score += 0.7
    if tree.find(exp.Window):
        score += 0.8
    if tree.find(exp.Subquery):
        score += 0.5
    if tree.find(exp.Case) or tree.find(exp.Coalesce):
        score += 0.4
    return round(min(score, 5.0), 2)


def run_stage5(rows: list[dict], cfg: VerificationConfig, dialect: str = "duckdb") -> tuple[list[dict], dict]:
    """Execute and score every surviving candidate; returns ALL annotated rows.

    Keeping both `verified_passed=True` and `verified_passed=False` rows in the
    Stage 5 artifact lets Stage 6 build (chosen, rejected) DPO preference pairs.
    """
    by_prompt: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_prompt[row["prompt_id"]].append(row)

    annotated: list[dict] = []
    reasons: Counter[str] = Counter()
    passed_count = 0
    prompt_verified_count = 0

    for idx, (pid, group) in enumerate(by_prompt.items(), 1):
        schema = group[0]["schema"]
        gold_sql = (group[0].get("gold_sql") or "").strip()

        # Execute every candidate in this prompt group.
        exec_results = [
            execute_sql(schema, r["sql"], dialect=dialect, timeout_seconds=cfg.timeout_seconds)
            for r in group
        ]
        if idx % 500 == 0:
            print(f"    [Stage 5] verified {idx}/{len(by_prompt)} prompt groups...", flush=True)

        # Decide the target result signature (either gold_sql or strict-majority consensus).
        target_sig = ""
        verify_mode = "consensus"
        group_fail_reason = ""

        if gold_sql:
            gold_res = execute_sql(schema, gold_sql, dialect=dialect, timeout_seconds=cfg.timeout_seconds)
            verify_mode = "gold_exec"
            if gold_res["ok"]:
                target_sig = gold_res["signature"]
            else:
                group_fail_reason = "gold_sql_error"
        else:
            valid_sigs = Counter(
                res["signature"]
                for res in exec_results
                if res["ok"] and (cfg.allow_empty_result or res["num_rows"] > 0)
            )
            if not valid_sigs:
                group_fail_reason = "no_valid_nonempty_candidate"
            else:
                top = valid_sigs.most_common(2)
                best_sig, best_votes = top[0]
                is_tie = len(top) > 1 and top[1][1] == best_votes
                if best_votes < cfg.min_consensus:
                    group_fail_reason = "below_min_consensus"
                elif is_tie:
                    group_fail_reason = "consensus_tie"
                else:
                    target_sig = best_sig

        # Annotate every candidate in the group.
        votes_for_target = sum(1 for res in exec_results if res["ok"] and res["signature"] == target_sig) if target_sig else 0
        pass_rate = round(votes_for_target / len(group), 3) if group else 0.0
        if target_sig and votes_for_target > 0:
            prompt_verified_count += 1

        if pass_rate == 1.0:
            diff_bucket = "easy_all_pass"
        elif pass_rate > 0.0:
            diff_bucket = "sweet_spot"  # 0 < pass@N < 1 -> best for SFT + DPO!
        else:
            diff_bucket = "unverified"

        for row, res in zip(group, exec_results):
            if not res["ok"]:
                passed = False
                fail_reason = "exec_error"
            elif not cfg.allow_empty_result and res["num_rows"] == 0 and not gold_sql:
                passed = False
                fail_reason = "empty_result"
            elif not target_sig:
                passed = False
                fail_reason = group_fail_reason
            elif res["signature"] == target_sig:
                passed = True
                fail_reason = ""
            else:
                passed = False
                fail_reason = "wrong_result_vs_gold" if gold_sql else "disagreed_with_consensus"

            complexity = score_sql_complexity(row["sql"], dialect=dialect)
            # Quality: 1.0-5.0 combining verification, consensus strength, and slight bonus for sweet_spot.
            if passed:
                quality = round(min(5.0, 3.8 + 1.0 * pass_rate + (0.2 if diff_bucket == "sweet_spot" else 0.0)), 2)
                passed_count += 1
            else:
                quality = 1.0 if fail_reason == "exec_error" else 2.0
                reasons[fail_reason] += 1

            deita = round(quality * complexity, 2)
            annotated.append(
                {
                    **row,
                    "verify_mode": verify_mode,
                    "exec_ok": res["ok"],
                    "exec_error": res["error"],
                    "exec_num_rows": res["num_rows"],
                    "result_signature": res["signature"],
                    "verified_passed": passed,
                    "failure_reason": fail_reason,
                    "pass_rate": pass_rate,
                    "difficulty_bucket": diff_bucket,
                    "quality_score": quality,
                    "complexity_score": complexity,
                    "deita_score": deita,
                }
            )

    metrics = {
        "stage": "5_verify_score",
        "input_prompts": len(by_prompt),
        "verified_prompts": prompt_verified_count,
        "input_rows": len(rows),
        "passed_rows": passed_count,
        "failed_rows": len(rows) - passed_count,
        "output_rows": passed_count,  # funnel counts verified passing rows
        "dropped_rows": len(rows) - passed_count,
        "drop_reasons": dict(reasons.most_common()),
    }
    return annotated, metrics
