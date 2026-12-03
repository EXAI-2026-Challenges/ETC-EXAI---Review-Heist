"""Write the harvest file for upload. Upload format is still unknown, so this writes
CSV + JSONL with review_id,text,sentiment and prints the sha256. It does NOT upload.

Usage: uv run python -m scraper.export [--db data/heist.db] [--out data/harvest]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from runlog import file_sha256
from scraper.store import Store


def load_reviews(db: str | Path) -> pd.DataFrame:
    with Store(db) as store:
        return pd.read_sql_query(
            "SELECT review_id, text, sentiment FROM reviews ORDER BY review_id", store.conn
        )


def export(db: str | Path, out: str | Path) -> dict[str, str]:
    df = load_reviews(db)
    if df["review_id"].duplicated().any():
        raise AssertionError("duplicate review_id in store")
    if (df["text"].str.strip() == "").any():
        raise AssertionError("empty review text in store")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"csv": out / "harvest.csv", "jsonl": out / "harvest.jsonl",
             "parquet": out / "harvest.parquet"}
    df.to_csv(paths["csv"], index=False)
    df.to_json(paths["jsonl"], orient="records", lines=True, force_ascii=False)
    df.to_parquet(paths["parquet"], index=False)
    return {k: file_sha256(p) for k, p in paths.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/heist.db")
    ap.add_argument("--out", default="data/harvest")
    a = ap.parse_args()
    for k, h in export(a.db, a.out).items():
        print(f"{k}: sha256={h}")


if __name__ == "__main__":
    main()
