"""Validate a Kaggle submission against test.csv before uploading.

Usage: uv run python -m submissions.validate_submission SUB.csv [--test data/test.csv]
Exit code 0 = valid, 1 = invalid (errors printed).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

LABELS = {"negative", "neutral", "positive"}


def validate(sub_path: str | Path, test_path: str | Path, test_id_col: str = "id") -> list[str]:
    errors: list[str] = []
    try:
        sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    except Exception as e:  # noqa: BLE001 - report any parse failure as invalid
        return [f"cannot read submission: {e}"]
    test_ids = pd.read_csv(test_path, dtype=str, usecols=[test_id_col])[test_id_col]

    if list(sub.columns) != ["id", "sentiment"]:
        return [f"columns must be exactly ['id', 'sentiment'], got {list(sub.columns)}"]

    if (sub["id"].str.strip() == "").any():
        errors.append(f"{(sub['id'].str.strip() == '').sum()} empty ids")
    dup = sub["id"][sub["id"].duplicated()]
    if len(dup):
        errors.append(f"{len(dup)} duplicate ids, e.g. {dup.head(3).tolist()}")
    missing = set(test_ids) - set(sub["id"])
    extra = set(sub["id"]) - set(test_ids)
    if missing:
        errors.append(f"{len(missing)} test ids missing, e.g. {sorted(missing)[:3]}")
    if extra:
        errors.append(f"{len(extra)} ids not in test.csv, e.g. {sorted(extra)[:3]}")
    if len(sub) != len(test_ids):
        errors.append(f"row count {len(sub)} != test rows {len(test_ids)}")
    bad = sub.loc[~sub["sentiment"].isin(LABELS), "sentiment"]
    if len(bad):
        errors.append(
            f"{len(bad)} invalid labels, e.g. {bad.unique()[:3].tolist()}; allowed {sorted(LABELS)}"
        )
    return errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--test-id-col", default="id")
    a = ap.parse_args()
    errors = validate(a.submission, a.test, a.test_id_col)
    if errors:
        print("INVALID:\n  - " + "\n  - ".join(errors))
        sys.exit(1)
    print(f"OK: {a.submission}")


if __name__ == "__main__":
    main()
