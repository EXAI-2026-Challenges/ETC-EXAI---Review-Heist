import pytest

from scraper.crawl import RawSaver, crawl
from scraper.store import Store
from tests.fake_archive import FakeArchive, FakeClient


def run(server, tmp_path, **kw):
    client_kw = {k: kw.pop(k) for k in ("crash_after_reveals", "expire_at_call") if k in kw}
    with Store(tmp_path / "h.db") as store:
        reason = crawl(FakeClient(server, **client_kw), store, RawSaver(tmp_path / "raw"), **kw)
        return reason, store.count_reviews(), store.review_ids()


def test_full_crawl(tmp_path):
    server = FakeArchive(n_reviews=23)
    reason, n, ids = run(server, tmp_path)
    assert reason == "end_of_archive"
    assert ids == {r["id"] for r in server.reviews}
    with Store(tmp_path / "h.db") as s:
        q = "SELECT text, sentiment FROM reviews WHERE review_id='R0004'"
        row = s.conn.execute(q).fetchone()
        assert row["text"] == "review 4 bzaf mli7 ✨"  # decoy pieces removed
        assert row["sentiment"] == "negative"
        assert s.conn.execute("SELECT COUNT(*) FROM skipped_cards").fetchone()[0] == 5
        assert s.get_meta("archive_size") == 23
        assert s.load_checkpoint("archive")["stop_reason"] == "end_of_archive"
        assert len(list((tmp_path / "raw").glob("*_reveal.json"))) == 23


def test_kill_and_resume_no_duplicates(tmp_path):
    server = FakeArchive(n_reviews=23)
    with pytest.raises(KeyboardInterrupt):
        run(server, tmp_path, crash_after_reveals=7)
    with Store(tmp_path / "h.db") as s:
        assert s.count_reviews() == 7
    reason, n, ids = run(server, tmp_path)  # restart, same server-side position
    assert reason == "end_of_archive"
    assert n == 23 and ids == {r["id"] for r in server.reviews}


def test_session_expiry_relogins(tmp_path):
    server = FakeArchive(n_reviews=12)
    reason, n, _ = run(server, tmp_path, expire_at_call=6)
    assert reason == "end_of_archive" and n == 12


def test_max_pages_then_continue(tmp_path):
    server = FakeArchive(n_reviews=23)
    assert run(server, tmp_path, max_pages=2)[0] == "max_pages"
    reason, n, _ = run(server, tmp_path)
    assert reason == "end_of_archive" and n == 23
