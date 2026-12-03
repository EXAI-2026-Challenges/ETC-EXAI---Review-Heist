import pandas as pd

from scraper.coverage import coverage_report
from scraper.crawl import RawSaver, crawl
from scraper.export import export
from scraper.store import Store
from tests.fake_archive import FakeArchive, FakeClient


def test_coverage_and_export(tmp_path):
    server = FakeArchive(n_reviews=20)
    db = tmp_path / "h.db"
    with Store(db) as s:
        crawl(FakeClient(server), s, RawSaver(tmp_path / "raw"), max_pages=2)  # 10 of 20
        rep = coverage_report(s)
    assert rep["unique_reviews"] == 10 and rep["coverage"] == 0.5
    assert not rep["gate_85_passed"]
    assert rep["id_sources"] == {"reveal.reviewId": 10}
    assert rep["skipped_cards"] == {"collapsed": 2}

    hashes = export(db, tmp_path / "out")
    df = pd.read_csv(tmp_path / "out" / "harvest.csv", dtype=str)
    assert list(df.columns) == ["review_id", "text", "sentiment"] and len(df) == 10
    assert hashes == export(db, tmp_path / "out")  # deterministic
