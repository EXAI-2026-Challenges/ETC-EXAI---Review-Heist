"""Merge single-fold artifact dirs (finetune.py --folds k, one process per fold) into one
artifact with the standard layout, so tune.py can blend it.

Why: on the RX 6750 XT (ROCm), VRAM held outside PyTorch's allocator leaks across folds in one
process and XLM-R OOMs on fold 1. One process per fold always starts with a clean GPU.

  oof.parquet          rows of all folds (folds must be disjoint and complete)
  test_probs.parquet   mean over folds
  holdout_probs.parquet mean over folds (if every fold has one)

Usage: uv run python -m model.merge_folds --name xlmt_sent_5f data/artifacts/<fold0> ... <fold4>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from model.artifacts import ART_DIR, PCOLS, load_holdout
from model.cv import macro_f1, per_class_f1
from model.data import CLASSES
from runlog import start_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--name", required=True)
    ap.add_argument("--n-folds", type=int, default=5)
    a = ap.parse_args()

    with start_run(f"merge_{a.name}", dirs=a.dirs) as run:
        oofs = [pd.read_parquet(Path(d) / "oof.parquet") for d in a.dirs]
        oof = pd.concat(oofs, ignore_index=True)
        if oof["id"].duplicated().any():
            raise SystemExit("folds overlap: an id appears in more than one fold artifact")
        if sorted(oof["fold"].unique()) != list(range(a.n_folds)):
            raise SystemExit(f"folds present {sorted(oof['fold'].unique())}, need all {a.n_folds}")

        def mean_probs(frames):
            base = frames[0].sort_values("id").reset_index(drop=True)
            for f in frames[1:]:
                if not f.sort_values("id")["id"].reset_index(drop=True).equals(base["id"]):
                    raise SystemExit("prediction ids differ between fold artifacts")
            base[PCOLS] = np.mean([f.sort_values("id")[PCOLS].to_numpy() for f in frames], 0)
            return base

        test = mean_probs([pd.read_parquet(Path(d) / "test_probs.parquet") for d in a.dirs])
        out = ART_DIR / f"{Path(run.path).stem}"
        out.mkdir(parents=True, exist_ok=True)
        oof.sort_values("id").to_parquet(out / "oof.parquet", index=False)
        test.to_parquet(out / "test_probs.parquet", index=False)

        pred = np.array(CLASSES)[oof[PCOLS].to_numpy().argmax(1)]
        result = {"cv": {"macro_f1": macro_f1(oof["label"], pred),
                         "per_class_f1": per_class_f1(oof["label"], pred),
                         "fold_macro_f1": {int(k): macro_f1(g["label"], np.array(CLASSES)[
                             g[PCOLS].to_numpy().argmax(1)]) for k, g in oof.groupby("fold")}}}
        holds = [load_holdout(d) for d in a.dirs]
        if all(h is not None for h in holds):
            hold = mean_probs(holds)
            hold.to_parquet(out / "holdout_probs.parquet", index=False)
            ph = np.array(CLASSES)[hold[PCOLS].to_numpy().argmax(1)]
            result["holdout"] = {"macro_f1": macro_f1(hold["label"], ph),
                                 "per_class_f1": per_class_f1(hold["label"], ph), "n": len(hold)}
        run.log(**result, artifacts=str(out))
        cv = result["cv"]
        print(f"{a.name}: OOF macro-F1 {cv['macro_f1']:.4f}  per-class {cv['per_class_f1']}")
        if "holdout" in result:
            print(f"{a.name}: HOLDOUT macro-F1 {result['holdout']['macro_f1']:.4f}  "
                  f"per-class {result['holdout']['per_class_f1']}")
        print(f"artifacts: {out}")


if __name__ == "__main__":
    main()
