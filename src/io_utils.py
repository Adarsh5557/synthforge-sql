"""Small helpers for Parquet I/O, JSON I/O, text normalization, and hashing."""

import hashlib
import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def sha256_text(text: str) -> str:
    """Return the hex SHA-256 hash of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace/punctuation for dedup & decontamination."""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def save_parquet(rows: list[dict], path: str | Path) -> None:
    """Save a list of flat (or JSON-serializable nested) dicts as a Parquet file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        # Write a tiny valid empty Parquet file with a placeholder column.
        table = pa.table({"_empty": pa.array([], type=pa.string())})
    else:
        # Store nested dicts/lists as JSON strings so PyArrow schemas stay simple & safe.
        clean_rows = []
        for row in rows:
            clean = {}
            for k, v in row.items():
                if isinstance(v, (dict, list)):
                    clean[k] = json.dumps(v, ensure_ascii=False)
                else:
                    clean[k] = v
            clean_rows.append(clean)
        table = pa.Table.from_pylist(clean_rows)
    pq.write_table(table, path)


def load_parquet(path: str | Path) -> list[dict]:
    """Load a Parquet file back into a list of plain Python dicts."""
    table = pq.read_table(path)
    if table.column_names == ["_empty"] and table.num_rows == 0:
        return []
    return table.to_pylist()


def save_json(data: dict | list, path: str | Path) -> None:
    """Write pretty-printed UTF-8 JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def save_jsonl(rows: list[dict], path: str | Path) -> None:
    """Write one JSON object per line (handy for Hugging Face trainers)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
