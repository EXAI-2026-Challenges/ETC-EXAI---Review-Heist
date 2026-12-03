"""SQLite store: reviews deduped on review_id, per-page fetch log with stop reasons,
and per-view crawl checkpoints so a killed crawl resumes cleanly."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from scraper.models import Review

SCHEMA = """
CREATE TABLE IF NOT EXISTS reviews (
    review_id   TEXT PRIMARY KEY,
    text        TEXT NOT NULL,
    sentiment   TEXT,
    rating      REAL,
    extra       TEXT NOT NULL DEFAULT '{}',
    source_view TEXT,
    first_seen  TEXT NOT NULL,
    last_seen   TEXT NOT NULL,
    seen_count  INTEGER NOT NULL DEFAULT 1
);
-- Same id seen again with different content: possible decoy / edit. Kept for recon.
CREATE TABLE IF NOT EXISTS review_conflicts (
    review_id TEXT NOT NULL,
    text      TEXT NOT NULL,
    sentiment TEXT,
    rating    REAL,
    view      TEXT,
    seen_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pages (
    view        TEXT NOT NULL,
    page_key    TEXT NOT NULL,
    status      TEXT NOT NULL,          -- ok | error | empty
    http_status INTEGER,
    n_items     INTEGER,
    n_new       INTEGER,
    raw_path    TEXT,
    stop_reason TEXT,                   -- set when this page ended the loop
    fetched_at  TEXT NOT NULL,
    PRIMARY KEY (view, page_key)
);
-- Which reviewTokens were already revealed, so a restart doesn't re-open them.
CREATE TABLE IF NOT EXISTS revealed (
    review_token TEXT PRIMARY KEY,
    review_id    TEXT,
    page_key     TEXT,
    raw_path     TEXT,
    revealed_at  TEXT NOT NULL
);
-- Cards the UI hides (collapsed): logged, not revealed by default.
CREATE TABLE IF NOT EXISTS skipped_cards (
    review_token TEXT PRIMARY KEY,
    page_key     TEXT,
    reason       TEXT,
    card         TEXT,
    seen_at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS crawl_state (
    view        TEXT PRIMARY KEY,
    cursor      TEXT,                   -- next page number / cursor to fetch
    done        INTEGER NOT NULL DEFAULT 0,
    stop_reason TEXT,
    updated_at  TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # --- reviews -------------------------------------------------------------

    def upsert_reviews(self, reviews: list[Review], view: str | None = None) -> int:
        """Insert new reviews, bump seen_count on repeats. Returns the number of new IDs.
        One transaction per call, so a page is either fully stored or not at all."""
        now = _now()
        n_new = 0
        with self.conn:
            for r in reviews:
                cur = self.conn.execute(
                    "INSERT OR IGNORE INTO reviews (review_id, text, sentiment, rating, extra,"
                    " source_view, first_seen, last_seen) VALUES (?,?,?,?,?,?,?,?)",
                    (r.review_id, r.text, r.sentiment, r.rating,
                     json.dumps(r.extra, ensure_ascii=False), view, now, now),
                )
                if cur.rowcount:
                    n_new += 1
                    continue
                old = self.conn.execute(
                    "SELECT text, sentiment, rating FROM reviews WHERE review_id=?",
                    (r.review_id,),
                ).fetchone()
                if tuple(old) != (r.text, r.sentiment, r.rating):
                    self.conn.execute(
                        "INSERT INTO review_conflicts VALUES (?,?,?,?,?,?)",
                        (r.review_id, r.text, r.sentiment, r.rating, view, now),
                    )
                self.conn.execute(
                    "UPDATE reviews SET last_seen=?, seen_count=seen_count+1 WHERE review_id=?",
                    (now, r.review_id),
                )
        return n_new

    def count_reviews(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]

    def review_ids(self) -> set[str]:
        return {row[0] for row in self.conn.execute("SELECT review_id FROM reviews")}

    def count_conflicts(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM review_conflicts").fetchone()[0]

    # --- pages + checkpoints -------------------------------------------------

    def record_page(
        self,
        view: str,
        page_key: str,
        status: str,
        *,
        http_status: int | None = None,
        n_items: int | None = None,
        n_new: int | None = None,
        raw_path: str | None = None,
        stop_reason: str | None = None,
    ) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO pages VALUES (?,?,?,?,?,?,?,?,?)",
                (view, str(page_key), status, http_status, n_items, n_new, raw_path,
                 stop_reason, _now()),
            )

    def page_done(self, view: str, page_key: str) -> bool:
        row = self.conn.execute(
            "SELECT status FROM pages WHERE view=? AND page_key=?", (view, str(page_key))
        ).fetchone()
        return row is not None and row["status"] == "ok"

    def save_checkpoint(
        self, view: str, cursor: str | None, *, done: bool = False, stop_reason: str | None = None
    ) -> None:
        if done and not stop_reason:
            raise ValueError("a finished view must record why it stopped")
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO crawl_state VALUES (?,?,?,?,?)",
                (view, cursor, int(done), stop_reason, _now()),
            )

    def load_checkpoint(self, view: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM crawl_state WHERE view=?", (view,)).fetchone()
        return dict(row) if row else None

    def mark_revealed(
        self, token: str, review_id: str | None, page_key: str, raw_path: str | None = None
    ) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO revealed VALUES (?,?,?,?,?)",
                (token, review_id, str(page_key), raw_path, _now()),
            )

    def is_revealed(self, token: str) -> bool:
        q = "SELECT 1 FROM revealed WHERE review_token=? AND review_id IS NOT NULL"
        return self.conn.execute(q, (token,)).fetchone() is not None

    def skip_card(self, token: str, page_key: str, reason: str, card: dict) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO skipped_cards VALUES (?,?,?,?,?)",
                (token, str(page_key), reason, json.dumps(card, ensure_ascii=False), _now()),
            )

    def set_meta(self, key: str, value) -> None:
        with self.conn:
            self.conn.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, json.dumps(value)))

    def get_meta(self, key: str, default=None):
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def stop_reasons(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM crawl_state ORDER BY view")]
