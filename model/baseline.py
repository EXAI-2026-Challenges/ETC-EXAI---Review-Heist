"""T8 baseline: char n-gram TF-IDF (+ word unigrams/bigrams) + logistic regression.

Usage: uv run python -m model.baseline --harvest data/harvest/harvest.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from model.artifacts import ART_DIR, folds_path, save_holdout_probs, save_test_probs
from model.cv import (
    assign_folds,
    check_no_leak,
    load_folds,
    macro_f1,
    per_class_f1,
    run_cv,
    save_folds,
    save_oof,
)
from model.data import CLASSES, load_harvest, load_test, script_mix
from runlog import file_sha256, start_run


def make_model(C: float = 4.0, char_range=(2, 5), seed: int = 42, analyzer: str = "char_wb",
               word: bool = True):
    """analyzer="char" (n-grams across word boundaries) without word n-grams is a second,
    more diverse lexical blend member."""
    char = TfidfVectorizer(analyzer=analyzer, ngram_range=char_range, min_df=2,
                           sublinear_tf=True, lowercase=True, max_features=300_000)
    feats = make_union(
        char,
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                        lowercase=True, token_pattern=r"(?u)\b\w+\b"),
    ) if word else char
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced", random_state=seed)
    return make_pipeline(feats, clf)


def probs_in_class_order(model, texts) -> np.ndarray:
    p = model.predict_proba(texts)
    classes = list(model.classes_)
    return np.column_stack([p[:, classes.index(c)] if c in classes else np.zeros(len(p))
                            for c in CLASSES])


def get_folds(harvest, harvest_sha: str, seed: int):
    path = folds_path(harvest_sha, seed)
    if path.exists():
        return load_folds(path)
    folds = assign_folds(harvest["id"], harvest["text"], harvest["label"], seed=seed)
    check_no_leak(folds)
    save_folds(folds, path, {"harvest_sha256": harvest_sha, "seed": seed, "n_splits": 5})
    return folds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harvest", default="data/harvest/harvest.parquet")
    ap.add_argument("--test", default="data/kaggle/test.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--C", type=float, default=4.0)
    ap.add_argument("--name", default="baseline_tfidf_lr")
    ap.add_argument("--analyzer", choices=["char_wb", "char"], default="char_wb")
    ap.add_argument("--no-word", action="store_true", help="char n-grams only")
    ap.add_argument("--drop-ids", default=None,
                    help="csv with an id column: removed from every fold's TRAINING part only")
    ap.add_argument("--extra-train", default=None,
                    help="harvest-format rows added to every fold's TRAINING part only")
    ap.add_argument("--holdout", default=None,
                    help="frozen holdout parquet (model.holdout); scored by the full model")
    a = ap.parse_args()

    harvest_sha = file_sha256(a.harvest)
    params = {"seed": a.seed, "C": a.C, "char_range": [2, 5], "analyzer": a.analyzer,
              "model": "tfidf_char_lr" if a.no_word else "tfidf_char+word_lr"}
    mk = dict(seed=a.seed, analyzer=a.analyzer, word=not a.no_word)
    with start_run(a.name, **params) as run:
        run.add_data("harvest", a.harvest)
        run.add_data("test", a.test)
        tr = load_harvest(a.harvest)
        te = load_test(a.test)
        folds = get_folds(tr, harvest_sha, a.seed)
        run.add_data("folds", folds_path(harvest_sha, a.seed))
        drop = ex = None
        if a.drop_ids:
            run.add_data("drop_ids", a.drop_ids)
            drop = set(pd.read_csv(a.drop_ids, dtype=str)["id"])
            print(f"dropping {len(drop & set(tr['id']))} flagged rows from training folds")
        if a.extra_train:
            run.add_data("extra_train", a.extra_train)
            ex = load_harvest(a.extra_train)
            if set(ex["id"]) & set(tr["id"]):
                raise SystemExit("--extra-train ids overlap the harvest (validation leak)")
            print(f"extra training rows: {len(ex)} {ex['label'].value_counts().to_dict()}")

        def fit_predict(xt, yt, xv):
            m = make_model(a.C, **mk).fit(xt, yt)
            return probs_in_class_order(m, xv)

        oof, scores = run_cv(tr["id"], tr["text"], tr["label"], folds, fit_predict,
                             drop_ids=drop, extra=ex)
        out = ART_DIR / Path(run.path).stem
        save_oof(oof, out / "oof.parquet")
        ft = tr[~tr["id"].isin(drop)] if drop else tr
        if ex is not None:
            ft = pd.concat([ft[["text", "label"]], ex[["text", "label"]]], ignore_index=True)
        full = make_model(a.C, **mk).fit(ft["text"], ft["label"])
        save_test_probs(out, te["id"], probs_in_class_order(full, te["text"]))
        hold_scores = None
        if a.holdout:
            run.add_data("holdout", a.holdout)
            ho = load_harvest(a.holdout)
            ph = probs_in_class_order(full, ho["text"])
            save_holdout_probs(out, ho["id"], ho["label"], ph)
            pred_h = np.array(CLASSES)[ph.argmax(1)]
            hold_scores = {"macro_f1": macro_f1(ho["label"], pred_h),
                           "per_class_f1": per_class_f1(ho["label"], pred_h), "n": len(ho)}
            print(f"HOLDOUT macro-F1 {hold_scores['macro_f1']:.4f}  "
                  f"per-class {hold_scores['per_class_f1']}")
        run.log(cv=scores, holdout=hold_scores, artifacts=str(out), n_train=len(tr),
                label_counts=tr["label"].value_counts().to_dict(),
                script_mix={"train": script_mix(tr["text"]), "test": script_mix(te["text"])})
        print(f"CV macro-F1 {scores['macro_f1']:.4f} ± {scores['fold_macro_f1_std']:.4f}  "
              f"per-class {scores['per_class_f1']}")
        print(f"artifacts: {out}")


if __name__ == "__main__":
    main()
