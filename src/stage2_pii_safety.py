"""Stage 2: Safety, Toxicity & PII Scrubbing (~$0, fast).

By default uses fast, zero-download regex patterns for PII (emails, phones,
SSNs, API keys) and a lightweight blocklist for obvious toxic/abusive phrasing.
If you install the optional `[pii]` extra (`presidio-analyzer` + spaCy model)
and set `use_presidio_if_installed: true`, it also runs Microsoft Presidio.
"""

import re
from collections import Counter

from src.config import PIISafetyConfig

PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "<EMAIL>"),
    ("api_key", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{12,}|AKIA[0-9A-Z]{16})\b"), "<API_KEY>"),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "<SSN>"),
    ("phone", re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{4}(?!\d)"), "<PHONE>"),
    ("ip_addr", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "<IP_ADDRESS>"),
]

# Simple baseline safety keyword list; swap in a local classifier (e.g. DeBERTa/Llama Guard)
# when scaling to untrusted public web text.
TOXIC_PATTERN = re.compile(
    r"\b(?:idiot|moron|stupid|hate\s+speech|kill\s+them|slur|harass)\b",
    flags=re.IGNORECASE,
)


def _scrub_with_regex(text: str) -> tuple[str, list[str]]:
    hits: list[str] = []
    cleaned = text
    for label, pattern, placeholder in PII_PATTERNS:
        if pattern.search(cleaned):
            hits.append(label)
            cleaned = pattern.sub(placeholder, cleaned)
    return cleaned, hits


def _try_load_presidio(enabled: bool):
    if not enabled:
        return None, None
    try:
        from presidio_analyzer import AnalyzerEngine
        from presidio_anonymizer import AnonymizerEngine

        return AnalyzerEngine(), AnonymizerEngine()
    except Exception:
        return None, None


def run_stage2(rows: list[dict], cfg: PIISafetyConfig) -> tuple[list[dict], dict]:
    """Redact/drop PII and drop unsafe or toxic rows."""
    analyzer, anonymizer = _try_load_presidio(cfg.use_presidio_if_installed)

    kept: list[dict] = []
    reasons: Counter[str] = Counter()
    pii_redacted_rows = 0
    pii_hits: Counter[str] = Counter()

    for row in rows:
        q = row["question"]
        sql = row["sql"]

        # 1. Safety / toxicity check
        if TOXIC_PATTERN.search(q) or TOXIC_PATTERN.search(sql):
            reasons["toxic_or_abusive"] += 1
            continue

        # 2. PII detection (regex + optional Presidio)
        clean_q, hits_q = _scrub_with_regex(q)
        clean_sql, hits_sql = _scrub_with_regex(sql)
        row_hits = list(set(hits_q + hits_sql))

        if analyzer is not None and anonymizer is not None:
            res_q = analyzer.analyze(text=clean_q, language="en")
            if res_q:
                clean_q = anonymizer.anonymize(text=clean_q, analyzer_results=res_q).text
                row_hits.extend(r.entity_type.lower() for r in res_q)

        if row_hits:
            for h in set(row_hits):
                pii_hits[h] += 1
            if not cfg.redact_pii:
                reasons["contains_pii"] += 1
                continue
            pii_redacted_rows += 1
            row = {**row, "question": clean_q, "sql": clean_sql, "pii_redacted": True}
        else:
            row = {**row, "pii_redacted": False}

        kept.append(row)

    metrics = {
        "stage": "2_pii_safety",
        "presidio_active": analyzer is not None,
        "input_rows": len(rows),
        "output_rows": len(kept),
        "dropped_rows": len(rows) - len(kept),
        "pii_redacted_rows": pii_redacted_rows,
        "pii_entity_counts": dict(pii_hits.most_common()),
        "drop_reasons": dict(reasons.most_common()),
    }
    return kept, metrics
