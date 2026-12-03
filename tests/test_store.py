import pytest

from scraper.models import Review
from scraper.store import Store


def R(i, text="t", **kw):
    return Review(review_id=i, text=text, **kw)


def test_same_id_twice_gives_one_row(tmp_path):
    with Store(tmp_path / "s.db") as s:
        assert s.upsert_reviews([R(1), R(2)], view="all") == 2
        assert s.upsert_reviews([R(1), R("2"), R(3)], view="sorted") == 1
        assert s.count_reviews() == 3
        row = s.conn.execute("SELECT seen_count FROM reviews WHERE review_id='1'").fetchone()
        assert row[0] == 2


def test_int_and_str_ids_dedup_together(tmp_path):
    with Store(tmp_path / "s.db") as s:
        s.upsert_reviews([R(7)])
        s.upsert_reviews([R(" 7 ")])
        assert s.review_ids() == {"7"}


def test_conflicting_content_is_logged_not_overwritten(tmp_path):
    with Store(tmp_path / "s.db") as s:
        s.upsert_reviews([R(1, "original", sentiment="positive")])
        s.upsert_reviews([R(1, "changed", sentiment="negative")])
        assert s.count_conflicts() == 1
        row = s.conn.execute("SELECT text FROM reviews WHERE review_id='1'").fetchone()
        assert row[0] == "original"


def test_empty_id_rejected():
    with pytest.raises(ValueError):
        R("  ")


def test_restart_reads_checkpoint(tmp_path):
    db = tmp_path / "s.db"
    s = Store(db)
    s.upsert_reviews([R(1), R(2)])
    s.record_page("all", 1, "ok", http_status=200, n_items=2, n_new=2)
    s.save_checkpoint("all", cursor="2")
    s.close()  # simulate the process dying after the checkpoint

    with Store(db) as s2:
        assert s2.load_checkpoint("all")["cursor"] == "2"
        assert s2.page_done("all", 1) and not s2.page_done("all", 2)
        assert s2.count_reviews() == 2
        assert s2.load_checkpoint("missing") is None


def test_finished_view_needs_stop_reason(tmp_path):
    with Store(tmp_path / "s.db") as s:
        with pytest.raises(ValueError):
            s.save_checkpoint("all", None, done=True)
        s.save_checkpoint("all", None, done=True, stop_reason="empty_page")
        assert s.stop_reasons()[0]["stop_reason"] == "empty_page"
