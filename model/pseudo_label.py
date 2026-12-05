"""Confident test predictions -> extra training rows for finetune.py --extra-train.

Usage: python -m model.pseudo_label <dir> [<dir> ...] [--min-prob 0.95] [--out <parquet>]
Several dirs: their raw test probabilities are averaged with equal weights (no bias).

Leak-free OOF: for validation fold k, pass only single-fold dirs of fold k (models that never
trained on fold k's rows). Labels from a blend of full 5-fold models carry information about every
fold's validation rows back into training, which inflates OOF slightly.
Ids are prefixed "pl_" so they can never collide with harvest ids.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from model.artifacts import PCOLS
from model.data import CLASSES, load_test
from model.tune import blend
from runlog import file_sha256, start_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--test", default="data/kaggle/test.csv")
    ap.add_argument("--min-prob", type=float, default=0.95)
    ap.add_argument("--out", default="data/pseudo/pseudo_labels.parquet")
    a = ap.parse_args()

    with start_run("pseudo_label", **vars(a)) as run:
        run.add_data("test", a.test)
        frames = [pd.read_parquet(Path(d) / "test_probs.parquet").sort_values("id")
                  .reset_index(drop=True) for d in a.dirs]
        probs = blend(frames, [1.0] * len(frames))
        te = load_test(a.test).merge(probs, on="id", validate="one_to_one")
        p = te[PCOLS].to_numpy()
        keep = p.max(1) >= a.min_prob
        out = pd.DataFrame({"review_id": "pl_" + te.loc[keep, "id"].astype(str),
                            "text": te.loc[keep, "text"],
                            "sentiment": [CLASSES[i] for i in p[keep].argmax(1)]})
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(a.out, index=False)
        counts = out["sentiment"].value_counts().to_dict()
        run.log(n_selected=int(keep.sum()), n_test=len(te), label_counts=counts,
                out=a.out, out_sha256=file_sha256(a.out))
        print(f"{keep.sum()} / {len(te)} test rows with max prob >= {a.min_prob}: {counts}")
        print(f"pseudo labels: {a.out}")


if __name__ == "__main__":
    main()
