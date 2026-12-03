"""Coverage report: unique IDs vs archive total, gaps, labels, stop reasons, anomalies.

Usage: uv run python -m scraper.coverage [--db data/heist.db]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter

from scraper.store import Store

GATE = 0.85


def coverage_report(store: Store) -> dict:
    size = store.get_meta("archive_size")
    n = store.count_reviews()
    rows = store.conn.execute("SELECT review_id, sentiment, extra FROM reviews").fetchall()
    id_sources = Counter(json.loads(r["extra"]).get("id_source") for r in rows)
    labels = Counter(r["sentiment"] for r in rows)
    label_mismatch = sum(
        1 for r in rows
        if (c := json.loads(r["extra"]).get("card_sentiment")) and c != r["sentiment"]
    )
    gaps = None
    nums = [int(m.group()) for r in rows if (m := re.search(r"\d+", r["review_id"]))]
    if nums and len(nums) == n:
        lo, hi = min(nums), max(nums)
        gaps = {"min": lo, "max": hi, "missing_in_range": (hi - lo + 1) - len(set(nums))}
    q = store.conn.execute
    sig = Counter(json.loads(r["extra"]).get("signal_code") for r in rows)
    sig.pop(None, None)
    rep = {
        "unique_reviews": n,
        "archive_size": size,
        "coverage": (n / size) if size else None,
        "gate_85_passed": bool(size) and n / size >= GATE,
        "id_sources": dict(id_sources),
        "labels": dict(labels),
        "card_vs_reveal_label_mismatch": label_mismatch,
        "id_conflicts": store.count_conflicts(),
        "repeat_sightings": q("SELECT COUNT(*) FROM reviews WHERE seen_count>1").fetchone()[0],
        "unparsed_reveals": q("SELECT COUNT(*) FROM revealed WHERE review_id IS NULL")
        .fetchone()[0],
        "skipped_cards": dict(q("SELECT reason, COUNT(*) FROM skipped_cards GROUP BY reason")
                              .fetchall()),
        "pages": dict(q("SELECT status, COUNT(*) FROM pages GROUP BY status").fetchall()),
        "numeric_id_gaps": gaps,
        # >0 means reviewId changes between sessions and coverage is overcounted
        "signal_codes_with_several_ids": sum(1 for v in sig.values() if v > 1),
        "stop_reasons": store.stop_reasons(),
    }
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/heist.db")
    a = ap.parse_args()
    with Store(a.db) as store:
        rep = coverage_report(store)
    print(json.dumps(rep, indent=2, ensure_ascii=False, default=str))
    cov = rep["coverage"]
    print(f"\nCOVERAGE: {cov:.2%}" if cov is not None else "\nCOVERAGE: unknown (no archive_size)")
    print("GATE B (>=85%):", "PASS" if rep["gate_85_passed"] else "NOT YET")


if __name__ == "__main__":
    main()
