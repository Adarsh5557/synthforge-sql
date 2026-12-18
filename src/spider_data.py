"""Loader for the official Spider Text-to-SQL benchmark (premai-io/spider on HF).

Strictly separates:
  - Train seeds: `type == "original"` (140 real SQLite DBs, 7,000 questions)
  - Held-out eval: `validation.json` (20 completely unseen SQLite DBs, 1,034 questions)
Zero database overlap is explicitly asserted so evaluation stays leakage-free.
"""

import json
import random
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

from src.schemas import register_sqlite_dir

SPIDER_HF_REPO = "premai-io/spider"


def download_spider(local_dir: str | Path) -> Path:
    """Download premai-io/spider (train.json, validation.json, and .sqlite DBs)."""
    from huggingface_hub import snapshot_download

    out = Path(local_dir)
    out.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=SPIDER_HF_REPO,
        repo_type="dataset",
        local_dir=str(out),
        ignore_patterns=["*.md", ".gitattributes"],
    )
    return out


def extract_sqlite_ddl(sqlite_path: Path) -> str:
    """Read clean CREATE TABLE statements directly from a SQLite file."""
    con = sqlite3.connect(f"file:{sqlite_path.as_posix()}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    try:
        rows = con.execute(
            "SELECT sql FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL "
            "ORDER BY name"
        ).fetchall()
    finally:
        con.close()

    stmts = []
    for (sql,) in rows:
        clean = re.sub(r"\r\n?", "\n", sql.strip())
        clean = re.sub(r"\n{2,}", "\n", clean)
        if not clean.endswith(";"):
            clean += ";"
        stmts.append(clean)
    return "\n".join(stmts)


def load_spider_splits(
    spider_dir: str | Path,
    seed: int = 42,
    max_train_ddl_chars: int = 6000,
) -> tuple[list[dict], list[dict]]:
    """Return (train_seeds_round_robin, heldout_dev_examples) and register SQLite DBs."""
    root = Path(spider_dir)
    db_root = root / "database"
    if not db_root.exists():
        raise FileNotFoundError(f"Spider database folder not found at {db_root}")

    train_raw = json.loads((root / "train.json").read_text(encoding="utf-8"))
    val_raw = json.loads((root / "validation.json").read_text(encoding="utf-8"))

    # Pre-cache DDLs for every available .sqlite file.
    ddl_cache: dict[str, str] = {}
    for db_folder in sorted(db_root.iterdir()):
        if not db_folder.is_dir():
            continue
        sqlite_file = db_folder / f"{db_folder.name}.sqlite"
        if sqlite_file.exists():
            try:
                ddl_cache[db_folder.name] = extract_sqlite_ddl(sqlite_file)
            except sqlite3.Error:
                continue

    register_sqlite_dir(db_root, ddl_cache)

    # 1. Held-out Spider Dev (1,034 official examples across 20 unseen DBs).
    heldout: list[dict] = []
    dev_dbs: set[str] = set()
    for i, item in enumerate(val_raw):
        db_id = item["db_id"]
        if db_id not in ddl_cache:
            continue
        dev_dbs.add(db_id)
        heldout.append(
            {
                "id": f"spider_dev_{i:04d}",
                "schema": db_id,
                "difficulty": "spider_dev",
                "question": item["question"].strip(),
                "gold_sql": item["query"].strip(),
            }
        )

    # 2. Train seeds (official 'original' split ONLY; exclude any dev DB or DK 'new_' variant).
    by_db: dict[str, list[dict]] = defaultdict(list)
    for i, item in enumerate(train_raw):
        if item.get("type") != "original":
            continue
        db_id = item["db_id"]
        if db_id in dev_dbs or db_id.removeprefix("new_") in dev_dbs:
            continue
        ddl = ddl_cache.get(db_id, "")
        if not ddl or len(ddl) > max_train_ddl_chars:
            continue
        by_db[db_id].append(
            {
                "seed_id": f"spider_tr_{i:04d}",
                "schema": db_id,
                "topic": "spider_seed",
                "difficulty": "medium",
                "question": item["question"].strip(),
                "gold_sql": item["query"].strip(),
            }
        )

    assert set(by_db.keys()).isdisjoint(dev_dbs), "Database leak between Spider train and dev!"

    # Shuffle within each DB, then interleave round-robin so every DB gets equal coverage.
    rng = random.Random(seed)
    db_names = sorted(by_db.keys())
    rng.shuffle(db_names)
    for name in db_names:
        rng.shuffle(by_db[name])

    seeds: list[dict] = []
    max_len = max((len(v) for v in by_db.values()), default=0)
    for idx in range(max_len):
        for name in db_names:
            if idx < len(by_db[name]):
                seeds.append(by_db[name][idx])

    return seeds, heldout
