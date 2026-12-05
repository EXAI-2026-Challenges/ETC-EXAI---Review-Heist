"""CV harness: deterministic, leak-free fold assignment saved to disk; OOF predictions; macro-F1.

Near-duplicate texts (same dedup_key) share a group, so they always land in the same fold.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from model.data import CLASSES, dedup_key

FitPredict = Callable[[Sequence[str], np.ndarray, Sequence[str]], np.ndarray]


def assign_folds(
    ids: Sequence, texts: Sequence[str], labels: Sequence[str], n_splits: int = 5, seed: int = 42
) -> pd.DataFrame:
    """Return a frame id, group, fold. Same inputs + seed -> same folds."""
    df = pd.DataFrame({"id": list(ids), "text": list(texts), "label": list(labels)})
    if df["id"].duplicated().any():
        raise ValueError("duplicate ids passed to assign_folds")
    # Sort by id first so fold assignment doesn't depend on input row order.
    df = df.sort_values("id", kind="stable").reset_index(drop=True)
    df["group"] = pd.factorize(df["text"].map(dedup_key))[0]
    df["fold"] = -1
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, val_idx) in enumerate(sgkf.split(df, df["label"], groups=df["group"])):
        df.loc[val_idx, "fold"] = k
    return df[["id", "group", "fold"]]


def check_no_leak(folds: pd.DataFrame) -> None:
    per_group = folds.groupby("group")["fold"].nunique()
    leaked = per_group[per_group > 1]
    if len(leaked):
        raise AssertionError(f"{len(leaked)} near-duplicate groups span several folds")
    if (folds["fold"] < 0).any():
        raise AssertionError("some rows have no fold")


def save_folds(folds: pd.DataFrame, path: str | Path, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(path, index=False)
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))


def load_folds(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"id": str})


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    return float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0))


def per_class_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> dict[str, float]:
    scores = f1_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    return {c: float(s) for c, s in zip(CLASSES, scores, strict=True)}


def run_cv(
    ids: Sequence, texts: Sequence[str], labels: Sequence[str], folds: pd.DataFrame,
    fit_predict: FitPredict, drop_ids=None, extra: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """fit_predict(train_texts, train_y, val_texts) -> probs (n_val, 3) in CLASSES order.
    Returns the OOF frame (id, fold, label, p_<class>) and a scores dict.
    drop_ids: ids removed from the TRAINING part of every fold (never from validation).
    extra: frame (text, label) appended to the TRAINING part of every fold only."""
    df = pd.DataFrame({"id": [str(i) for i in ids], "text": list(texts), "label": list(labels)})
    f = folds.assign(id=folds["id"].astype(str))[["id", "fold"]]
    df = df.merge(f, on="id", how="left", validate="one_to_one")
    if df["fold"].isna().any():
        raise ValueError("some ids have no fold assignment; refit folds")
    probs = np.full((len(df), len(CLASSES)), np.nan)
    fold_scores = {}
    for k in sorted(df["fold"].unique()):
        tr, va = df["fold"] != k, df["fold"] == k
        if drop_ids is not None:
            tr = tr & ~df["id"].isin({str(i) for i in drop_ids})
        xt, yt = df.loc[tr, "text"].tolist(), df.loc[tr, "label"].to_numpy()
        if extra is not None:
            xt, yt = xt + list(extra["text"]), np.concatenate([yt, extra["label"].to_numpy()])
        p = np.asarray(fit_predict(xt, yt, df.loc[va, "text"].tolist()))
        if p.shape != (va.sum(), len(CLASSES)):
            want = (va.sum(), len(CLASSES))
            raise ValueError(f"fold {k}: expected probs shape {want}, got {p.shape}")
        probs[va.to_numpy()] = p
        fold_scores[int(k)] = macro_f1(df.loc[va, "label"], np.array(CLASSES)[p.argmax(1)])
    oof = df[["id", "fold", "label"]].copy()
    for j, c in enumerate(CLASSES):
        oof[f"p_{c}"] = probs[:, j]
    pred = np.array(CLASSES)[probs.argmax(1)]
    scores = {
        "macro_f1": macro_f1(oof["label"], pred),
        "per_class_f1": per_class_f1(oof["label"], pred),
        "fold_macro_f1": fold_scores,
        "fold_macro_f1_std": float(np.std(list(fold_scores.values()))),
    }
    return oof, scores


def save_oof(oof: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(path, index=False)


def _plumbing_model(train_texts, train_y, val_texts) -> np.ndarray:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(vec.fit_transform(train_texts), train_y)
    p = clf.predict_proba(vec.transform(val_texts))
    order = [list(clf.classes_).index(c) for c in CLASSES]
    return p[:, order]


def main() -> None:
    ap = argparse.ArgumentParser(description="Plumbing check: CV on DUMMY random labels.")
    ap.add_argument("--csv", default="data/kaggle/test.csv")
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--text-col", default="review")
    ap.add_argument("--out", default="data/plumbing")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    df = pd.read_csv(a.csv, dtype={a.id_col: str})
    rng = np.random.default_rng(a.seed)
    y = rng.choice(CLASSES, size=len(df))  # random labels: tests the pipes, never trains for real
    folds = assign_folds(df[a.id_col], df[a.text_col].fillna(""), y, seed=a.seed)
    check_no_leak(folds)
    out = Path(a.out)
    save_folds(folds, out / "folds.csv", {"dummy_labels": True, "seed": a.seed, "n_splits": 5})
    oof, scores = run_cv(df[a.id_col], df[a.text_col].fillna(""), y, folds, _plumbing_model)
    save_oof(oof, out / "oof.parquet")
    n_groups, n = folds["group"].nunique(), len(folds)
    print(f"rows={n} groups={n_groups} (near-dup rows merged: {n - n_groups})")
    print(f"fold sizes={folds['fold'].value_counts().sort_index().tolist()}")
    print(f"dummy macro-F1={scores['macro_f1']:.3f} (expect ~0.33 on random labels)")


if __name__ == "__main__":
    main()
