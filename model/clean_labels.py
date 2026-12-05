"""Label cleaning (confident learning) + extra rows for the next training round.

1. flags   : training rows where the blend's out-of-fold prediction disagrees with the label
             with confidence >= --thr  ->  data/clean/flags.csv (id, label, predicted, confidence, text)
2. extra   : labelled reviews scraped after the 4,094-row snapshot (not in the harvest, no
             near-duplicate of a harvest text)  ->  data/extra/new_reviews.parquet
3. ablation: TF-IDF trained with flags dropped / extra rows / both, always scored on the
             ORIGINAL labels of the original 4,094 rows (same folds). --leak-check adds strictly
             nested flags (for validation fold k, flags come from TF-IDF models that never saw
             fold k) to measure how optimistic the blend-flag gain is.

Usage:
  python -m model.clean_labels flags --thr 0.8 <blend member artifact dirs...>
  python -m model.clean_labels extra --db data/heist.db
  python -m model.clean_labels ablation [--leak-check]
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from model.artifacts import PCOLS, load_artifact
from model.baseline import get_folds, make_model, probs_in_class_order
from model.cv import macro_f1, per_class_f1, run_cv
from model.data import CLASSES, dedup_key, load_harvest
from runlog import file_sha256, start_run

HARVEST = "data/harvest_full/harvest.parquet"
FLAGS = Path("data/clean/flags.csv")
EXTRA = Path("data/extra/new_reviews.parquet")


def blend_oof(dirs: list[str]) -> pd.DataFrame:
    o = [load_artifact(d)[0].sort_values("id").reset_index(drop=True) for d in dirs]
    for x in o[1:]:
        assert x["id"].equals(o[0]["id"]), "member OOF ids differ"
    out = o[0][["id", "fold", "label"]].copy()
    out[PCOLS] = np.mean([x[PCOLS].to_numpy() for x in o], 0)
    return out


def make_flags(oof: pd.DataFrame, thr: float) -> pd.DataFrame:
    p = oof[PCOLS].to_numpy()
    pred = np.array(CLASSES)[p.argmax(1)]
    conf = p.max(1)
    m = (pred != oof["label"].to_numpy()) & (conf >= thr)
    return pd.DataFrame({"id": oof["id"][m], "label": oof["label"][m], "predicted": pred[m],
                         "confidence": conf[m].round(4)})


def cmd_flags(a) -> None:
    with start_run("clean_flags", thr=a.thr, members=a.dirs) as run:
        oof = blend_oof(a.dirs)
        print(f"blend OOF macro-F1 {macro_f1(oof['label'], np.array(CLASSES)[oof[PCOLS].to_numpy().argmax(1)]):.4f}")
        fl = make_flags(oof, a.thr)
        tr = load_harvest(HARVEST).set_index("id")
        fl["text"] = fl["id"].map(tr["text"])
        FLAGS.parent.mkdir(parents=True, exist_ok=True)
        fl.sort_values("confidence", ascending=False).to_csv(FLAGS, index=False)
        trans = (fl["label"] + " -> " + fl["predicted"]).value_counts().to_dict()
        for t in (0.7, 0.8, 0.9):
            print(f"  thr {t}: {len(make_flags(oof, t))} flags")
        print(f"flags at {a.thr}: {len(fl)} ({len(fl) / len(oof):.1%})  {trans}")
        run.add_data("flags", FLAGS)
        run.log(n_flags=len(fl), transitions=trans)
        print(FLAGS)


def cmd_extra(a) -> None:
    tr = load_harvest(HARVEST)
    with sqlite3.connect(a.db) as c:
        db = pd.read_sql_query("SELECT review_id, text, sentiment FROM reviews", c)
    new = db[~db["review_id"].astype(str).isin(set(tr["id"]))].copy()
    keys = set(tr["text"].map(dedup_key))
    dup = new["text"].map(dedup_key).isin(keys)
    new = new[~dup & new["text"].str.strip().ne("")]
    new = new.drop_duplicates("review_id")
    EXTRA.parent.mkdir(parents=True, exist_ok=True)
    new.to_parquet(EXTRA, index=False)
    with start_run("clean_extra", db=a.db) as run:
        run.add_data("extra", EXTRA)
        run.log(n=len(new), dropped_near_dups=int(dup.sum()),
                labels=new["sentiment"].value_counts().to_dict())
    print(f"{len(new)} new labelled reviews ({int(dup.sum())} near-duplicates of training text "
          f"dropped) {new['sentiment'].value_counts().to_dict()} -> {EXTRA}")


def tfidf_cv(tr, folds, drop=None, extra=None, nested_flag_thr=None):
    """TF-IDF CV scored on the original labels. nested_flag_thr: per validation fold k, flag
    the training rows with an inner CV over the other folds only (no fold-k information)."""
    def fit_predict(xt, yt, xv):
        return probs_in_class_order(make_model(4.0).fit(xt, yt), xv)

    if nested_flag_thr is None:
        oof, sc = run_cv(tr["id"], tr["text"], tr["label"], folds, fit_predict, drop_ids=drop,
                         extra=extra)
        return sc
    f = folds.assign(id=folds["id"].astype(str))[["id", "fold"]]
    df = tr.merge(f, on="id")
    probs = np.zeros((len(df), 3))
    for k in sorted(df["fold"].unique()):
        inner = df[df["fold"] != k]
        inner_oof, _ = run_cv(inner["id"], inner["text"], inner["label"],
                              folds[folds["fold"] != k], fit_predict)
        fl = set(make_flags(inner_oof, nested_flag_thr)["id"])
        t = inner[~inner["id"].isin(fl)]
        xt, yt = list(t["text"]), t["label"].to_numpy()
        if extra is not None:
            xt, yt = xt + list(extra["text"]), np.concatenate([yt, extra["label"].to_numpy()])
        va = df["fold"] == k
        probs[va.to_numpy()] = fit_predict(xt, yt, list(df.loc[va, "text"]))
    pred = np.array(CLASSES)[probs.argmax(1)]
    return {"macro_f1": macro_f1(df["label"], pred), "per_class_f1": per_class_f1(df["label"], pred)}


def cmd_ablation(a) -> None:
    tr = load_harvest(HARVEST)
    folds = get_folds(tr, file_sha256(HARVEST), 42)
    drop = set(pd.read_csv(FLAGS, dtype=str)["id"]) if FLAGS.exists() else None
    ex = load_harvest(str(EXTRA)) if EXTRA.exists() else None
    rows = {"baseline": tfidf_cv(tr, folds)}
    if drop:
        rows["drop blend flags"] = tfidf_cv(tr, folds, drop=drop)
    if ex is not None:
        rows["extra rows"] = tfidf_cv(tr, folds, extra=ex)
    if drop and ex is not None:
        rows["drop + extra"] = tfidf_cv(tr, folds, drop=drop, extra=ex)
    if a.leak_check:
        tf_oof, _ = run_cv(tr["id"], tr["text"], tr["label"], folds,
                           lambda xt, yt, xv: probs_in_class_order(make_model(4.0).fit(xt, yt), xv))
        rows["drop TF-IDF flags (leaky)"] = tfidf_cv(tr, folds, drop=set(make_flags(tf_oof, a.thr)["id"]))
        rows["drop TF-IDF flags (nested)"] = tfidf_cv(tr, folds, nested_flag_thr=a.thr)
    with start_run("clean_ablation", thr=a.thr) as run:
        run.log(results=rows)
    base = rows["baseline"]["macro_f1"]
    print("| TF-IDF variant | OOF macro-F1 | vs baseline | neutral F1 |\n|---|---|---|---|")
    for k, v in rows.items():
        print(f"| {k} | {v['macro_f1']:.4f} | {v['macro_f1'] - base:+.4f} | "
              f"{v['per_class_f1']['neutral']:.3f} |")
    if a.leak_check:
        leak = rows["drop TF-IDF flags (leaky)"]["macro_f1"] - rows["drop TF-IDF flags (nested)"]["macro_f1"]
        print(f"\nmeasured flag leak (TF-IDF flags, leaky - nested): {leak:+.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("flags"); f.add_argument("dirs", nargs="+"); f.add_argument("--thr", type=float, default=0.8)
    e = sub.add_parser("extra"); e.add_argument("--db", default="data/heist.db")
    b = sub.add_parser("ablation"); b.add_argument("--leak-check", action="store_true")
    b.add_argument("--thr", type=float, default=0.8)
    a = ap.parse_args()
    {"flags": cmd_flags, "extra": cmd_extra, "ablation": cmd_ablation}[a.cmd](a)


if __name__ == "__main__":
    main()
