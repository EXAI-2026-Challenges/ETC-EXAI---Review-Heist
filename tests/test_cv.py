import numpy as np
import pandas as pd
import pytest

from model.cv import (
    _plumbing_model,
    assign_folds,
    check_no_leak,
    load_folds,
    macro_f1,
    per_class_f1,
    run_cv,
    save_folds,
)
from model.data import CLASSES, dedup_key


def make_data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    words = ["bzaf", "mli7", "khayeb", "zwin", "c'est", "top", "nul", "مليح", "خايب", "3jbni"]
    texts = [" ".join(rng.choice(words, 4)) + f" {i}" for i in range(n)]
    # inject near-duplicates of the first 20 rows (case / punctuation / elongation)
    texts += [t.upper() + "!!!" for t in texts[:20]]
    texts += [t.replace("bzaf", "bzaaaaf") for t in texts[:20]]
    ids = [f"r{i}" for i in range(len(texts))]
    labels = rng.choice(CLASSES, len(texts))
    return ids, texts, labels


def test_dedup_key_merges_variants():
    assert dedup_key("Mli7 BZAAAAF!!!") == dedup_key("mli7  bzaaf")
    assert dedup_key("مَلِيح") == dedup_key("مليح")
    assert dedup_key("3jbni") != dedup_key("jbni")  # Arabizi digits are kept


def test_folds_deterministic_and_order_independent():
    ids, texts, labels = make_data()
    a = assign_folds(ids, texts, labels, seed=1)
    b = assign_folds(ids[::-1], texts[::-1], labels[::-1], seed=1)
    pd.testing.assert_frame_equal(a, b)
    c = assign_folds(ids, texts, labels, seed=2)
    assert not a["fold"].equals(c["fold"])


def test_no_near_duplicate_leak():
    ids, texts, labels = make_data()
    folds = assign_folds(ids, texts, labels)
    check_no_leak(folds)
    assert folds["group"].nunique() < len(folds)  # the injected dups were grouped
    assert sorted(folds["fold"].unique()) == [0, 1, 2, 3, 4]


def test_leak_detected():
    bad = pd.DataFrame({"id": ["a", "b"], "group": [0, 0], "fold": [0, 1]})
    with pytest.raises(AssertionError):
        check_no_leak(bad)


def test_save_load_roundtrip(tmp_path):
    ids, texts, labels = make_data()
    folds = assign_folds(ids, texts, labels)
    save_folds(folds, tmp_path / "folds.csv", {"seed": 42})
    back = load_folds(tmp_path / "folds.csv")
    assert back["fold"].tolist() == folds["fold"].tolist()
    assert (tmp_path / "folds.meta.json").exists()


def test_run_cv_end_to_end():
    ids, texts, labels = make_data()
    folds = assign_folds(ids, texts, labels)
    oof, scores = run_cv(ids, texts, labels, folds, _plumbing_model)
    assert len(oof) == len(ids)
    p = oof[[f"p_{c}" for c in CLASSES]].to_numpy()
    assert not np.isnan(p).any()
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    assert set(scores["fold_macro_f1"]) == {0, 1, 2, 3, 4}
    assert 0 <= scores["macro_f1"] <= 1


def test_metrics():
    y = ["negative", "neutral", "positive", "positive"]
    assert macro_f1(y, y) == 1.0
    pc = per_class_f1(y, ["negative", "positive", "positive", "positive"])
    assert pc["neutral"] == 0.0 and pc["negative"] == 1.0
