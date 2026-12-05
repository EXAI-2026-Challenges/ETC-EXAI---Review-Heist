"""model.extend_folds: old rows keep their fold, near-duplicates follow their group, no leak."""

import numpy as np
import pandas as pd
import pytest

from model.cv import assign_folds, check_no_leak
from model.extend_folds import extend_folds


def frame(n, start, rng, labels=("positive", "negative", "neutral"), p=(0.6, 0.3, 0.1)):
    lab = rng.choice(labels, n, p=p)
    return pd.DataFrame({"id": [f"r{start + i:05d}" for i in range(n)],
                         "text": [f"review number {start + i} {lab[i]}" for i in range(n)],
                         "label": lab})


def test_extend_keeps_old_and_balances():
    rng = np.random.default_rng(0)
    old_h = frame(500, 0, rng)
    old = assign_folds(old_h["id"], old_h["text"], old_h["label"])
    dup = old_h.iloc[[3, 7]].assign(id=["d1", "d2"], text=lambda d: d["text"].str.upper() + " !!")
    h = pd.concat([old_h, frame(100, 1000, rng), dup], ignore_index=True)

    f = extend_folds(old, old_h, h)
    check_no_leak(f)
    assert len(f) == len(h) and set(f["id"]) == set(h["id"])
    m = old.merge(f, on="id")
    assert (m["fold_x"] == m["fold_y"]).all() and (m["group_x"] == m["group_y"]).all()
    by_id = f.set_index("id")["fold"]
    assert by_id["d1"] == by_id[old_h["id"][3]] and by_id["d2"] == by_id[old_h["id"][7]]
    counts = pd.crosstab(f.merge(h, on="id")["fold"], f.merge(h, on="id")["label"])
    assert (counts.max() - counts.min()).max() <= 2


def test_extend_rejects_changed_old_rows():
    rng = np.random.default_rng(1)
    old_h = frame(100, 0, rng)
    old = assign_folds(old_h["id"], old_h["text"], old_h["label"])
    h = old_h.copy()
    h.loc[0, "label"] = "neutral" if h.loc[0, "label"] != "neutral" else "positive"
    with pytest.raises(ValueError, match="changed"):
        extend_folds(old, old_h, h)
    with pytest.raises(ValueError, match="missing"):
        extend_folds(old, old_h, old_h.iloc[1:])


def test_extend_without_near_duplicates():
    rng = np.random.default_rng(2)
    old_h = frame(100, 0, rng)
    old = assign_folds(old_h["id"], old_h["text"], old_h["label"])
    f = extend_folds(old, old_h, pd.concat([old_h, frame(20, 500, rng)], ignore_index=True))
    check_no_leak(f)
    assert len(f) == 120
