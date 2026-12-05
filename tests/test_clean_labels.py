import numpy as np
import pandas as pd

from model.clean_labels import make_flags
from model.cv import run_cv
from model.data import CLASSES


def _data(n=50):
    rng = np.random.default_rng(0)
    ids = [f"r{i}" for i in range(n)]
    labels = np.array(CLASSES)[rng.integers(0, 3, n)]
    folds = pd.DataFrame({"id": ids, "fold": np.arange(n) % 5, "group": ids})
    return ids, [f"text {i}" for i in range(n)], labels, folds


def test_drop_ids_only_from_training_never_validation():
    ids, texts, labels, folds = _data()
    drop = {"r0", "r1", "r7"}
    seen = []

    def fp(xt, yt, xv):
        seen.append((set(xt), set(xv)))
        return np.full((len(xv), 3), 1 / 3)

    extra = pd.DataFrame({"text": ["extra a", "extra b"], "label": ["neutral", "positive"]})
    oof, _ = run_cv(ids, texts, labels, folds, fp, drop_ids=drop, extra=extra)
    assert len(oof) == len(ids)                       # every row still validated
    for xt, xv in seen:
        assert not ({f"text {i[1:]}" for i in drop} & xt)   # dropped from training
        assert {"extra a", "extra b"} <= xt and not ({"extra a", "extra b"} & xv)
    validated = set().union(*(xv for _, xv in seen))
    assert {"text 0", "text 1", "text 7"} <= validated   # but still in validation


def test_make_flags_finds_planted_mislabel():
    oof = pd.DataFrame({"id": ["a", "b", "c"], "fold": [0, 1, 2],
                        "label": ["positive", "neutral", "negative"],
                        "p_negative": [0.05, 0.1, 0.6], "p_neutral": [0.05, 0.2, 0.3],
                        "p_positive": [0.9, 0.7, 0.1]})
    fl = make_flags(oof, 0.8)
    assert list(fl["id"]) == []                       # b disagrees but only at 0.7
    oof.loc[1, ["p_neutral", "p_positive"]] = [0.05, 0.85]
    assert list(make_flags(oof, 0.8)["id"]) == ["b"]
