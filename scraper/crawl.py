"""Crawl loop: bootstrap -> reveal every visible card -> next page, until the archive ends.

The flowToken is chained through every call, so this is strictly sequential. Every raw response
is saved under data/raw/ so parser fixes never need a re-crawl. Every stop records a reason.

Usage: uv run python -m scraper.crawl [--db data/heist.db] [--max-pages N] [--reveal-collapsed]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from itertools import count
from pathlib import Path

from dotenv import load_dotenv

from scraper.client import ApiError, HeistClient, SessionExpired
from scraper.parse import review_from_reveal
from scraper.store import Store

log = logging.getLogger("crawl")

VIEW = "archive"  # one sequential view; kept as a key so other views can be added after recon


class RawSaver:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        start = max((int(p.name.split("_")[0]) for p in root.glob("*.json")), default=0) + 1
        self._n = count(start)

    def save(self, kind: str, data: dict) -> str:
        path = self.root / f"{next(self._n):07d}_{kind}.json"
        path.write_text(json.dumps(data, ensure_ascii=False))
        return str(path)


def ensure_session(client, store: Store) -> None:
    try:
        me = client.me()
    except (SessionExpired, ApiError) as e:
        # The frontend treats any error on /session/me as "logged out" (403 when no session).
        if isinstance(e, ApiError) and e.status not in (401, 403):
            raise
        me = {}
    if not me.get("authenticated"):
        me = client.login()
        if not me.get("authenticated"):
            raise RuntimeError("login failed: check HEIST_USERNAME / HEIST_PASSWORD")
        me = client.me()
    store.set_meta("archive_size", me.get("archiveSize"))
    store.set_meta("page_size", me.get("pageSize"))
    store.set_meta("session", {k: me.get(k) for k in ("teamEmail", "currentStage")})


def crawl(
    client,
    store: Store,
    raw: RawSaver,
    *,
    max_pages: int | None = None,
    reveal_collapsed: bool = False,
    max_relogins: int = 5,
) -> str:
    """Returns the stop reason (also saved in crawl_state)."""
    relogins = 0
    pages_done = 0
    while True:
        try:
            ensure_session(client, store)
            state = client.bootstrap()
            page_key = "start"
            saved = store.load_checkpoint(VIEW)
            if saved and saved["cursor"] and not saved["done"]:
                # A new session restarts at page 1; try jumping to the saved cursor.
                try:
                    state = client.page(saved["cursor"], state["flowToken"])
                    page_key = saved["cursor"]
                    log.info("resumed at saved cursor")
                except ApiError as e:
                    log.warning("could not resume at saved cursor (%s); starting at page 1", e)
                    state = client.bootstrap()
            while True:
                raw_path = raw.save("page", state)
                cards = state.get("cards") or []
                flow = state["flowToken"]
                if not cards:
                    return _stop(store, page_key, raw_path, "empty_page")
                n_items = n_new = 0
                for card in cards:
                    token = card["reviewToken"]
                    if card.get("collapsed") and not reveal_collapsed:
                        store.skip_card(token, page_key, "collapsed", card)
                        continue
                    if store.is_revealed(token) and card.get("seen"):
                        continue  # stored before a crash, and the server counts it as read
                    rev = client.reveal(token, flow)
                    flow = rev.get("flowToken", flow)
                    rp = raw.save("reveal", rev)
                    try:
                        review = review_from_reveal(card, rev)
                    except ValueError as e:
                        log.warning("parse failed on %s: %s (raw %s)", token, e, rp)
                        store.mark_revealed(token, None, page_key, rp)
                        continue
                    n_items += 1
                    n_new += store.upsert_reviews([review], view=VIEW)
                    store.mark_revealed(token, review.review_id, page_key, rp)
                nxt = state.get("nextCursor")
                store.record_page(VIEW, page_key, "ok", http_status=200, n_items=n_items,
                                  n_new=n_new, raw_path=raw_path)
                pages_done += 1
                log.info("page %s: %d revealed, %d new, total %d", page_key, n_items, n_new,
                         store.count_reviews())
                if not nxt:
                    return _stop(store, page_key, raw_path, "end_of_archive")
                if max_pages is not None and pages_done >= max_pages:
                    store.save_checkpoint(VIEW, str(nxt))
                    return "max_pages"
                store.save_checkpoint(VIEW, str(nxt))
                state = client.page(nxt, flow)
                page_key = str(nxt)
                store.set_meta("current_page_key", page_key)
        except SessionExpired:
            relogins += 1
            log.warning("session expired, re-login %d/%d", relogins, max_relogins)
            if relogins > max_relogins:
                return _stop(store, store.get_meta("current_page_key"), None, "session_expired")
        except ApiError as e:
            return _stop(store, store.get_meta("current_page_key"), None, f"http_{e.status}: {e}")


def _stop(store: Store, page_key, raw_path, reason: str) -> str:
    if page_key is not None:
        store.record_page(VIEW, page_key, "ok" if reason == "end_of_archive" else "stop",
                          raw_path=raw_path, stop_reason=reason)
    store.save_checkpoint(VIEW, None, done=reason == "end_of_archive", stop_reason=reason)
    log.info("stopped: %s", reason)
    return reason


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/heist.db")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--max-pages", type=int)
    ap.add_argument("--min-interval", type=float, default=3.0, help="seconds between requests")
    ap.add_argument("--reveal-collapsed", action="store_true")
    ap.add_argument("--browser", choices=["none", "firefox", "chromium"], default="firefox",
                    help="run API calls inside a real browser via Playwright (none = plain httpx)")
    ap.add_argument("--headed", action="store_true", help="show the browser window")
    ap.add_argument("--profile", default="data/browser_profile",
                    help="browser profile dir; keeps the session cookie between runs")
    a = ap.parse_args()
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    missing = [k for k in ("HEIST_USERNAME", "HEIST_PASSWORD") if not os.environ.get(k)]
    if missing:
        raise SystemExit(f"missing {', '.join(missing)}: cp .env.example .env and fill them in")
    if a.browser == "none":
        client = HeistClient(min_interval=a.min_interval)
    else:
        from scraper.browser_client import BrowserClient

        client = BrowserClient(browser=a.browser, headless=not a.headed,
                               user_data_dir=a.profile, min_interval=a.min_interval)
    with Store(a.db) as store:
        try:
            reason = crawl(client, store, RawSaver(Path(a.raw)), max_pages=a.max_pages,
                           reveal_collapsed=a.reveal_collapsed)
        finally:
            client.close()
        size = store.get_meta("archive_size")
        n = store.count_reviews()
        print(f"stop={reason} reviews={n} archive_size={size}"
              + (f" coverage={n / size:.1%}" if size else ""))


if __name__ == "__main__":
    main()
