"""Re-decode stored review text from the saved raw reveal responses (no re-crawl).
Run after a parser fix.  Usage: uv run python -m scraper.reparse [--db data/heist.db]
"""

from __future__ import annotations

import argparse
import json

from scraper.parse import decode_pieces
from scraper.store import Store


def reparse(store: Store) -> int:
    rows = store.conn.execute(
        "SELECT review_id, raw_path FROM revealed"
        " WHERE review_id IS NOT NULL AND raw_path IS NOT NULL"
    ).fetchall()
    changed = 0
    with store.conn:
        for rid, path in rows:
            rev = json.loads(open(path, encoding="utf-8").read())
            text = decode_pieces(rev["flowToken"], rev.get("pieces", []), rev.get("span", -1))
            if text is None:
                continue
            cur = store.conn.execute(
                "UPDATE reviews SET text=? WHERE review_id=? AND text<>?",
                (text.strip(), rid, text.strip()),
            )
            changed += cur.rowcount
    return changed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/heist.db")
    a = ap.parse_args()
    with Store(a.db) as store:
        print(f"updated {reparse(store)} reviews")


if __name__ == "__main__":
    main()
