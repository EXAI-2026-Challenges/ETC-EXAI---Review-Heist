"""T12: turn a blend dir (from tune.py) or a single artifact dir into a validated submission.

Usage: uv run python -m model.predict data/artifacts/<blend_or_run> [--name final]
Writes submissions/out/<name>.csv and runs the validator. Does NOT submit to Kaggle.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from model.artifacts import PCOLS
from model.tune import apply_bias
from runlog import file_sha256, start_run
from submissions.validate_submission import validate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("artifact_dir")
    ap.add_argument("--test", default="data/kaggle/test.csv")
    ap.add_argument("--name", default="submission")
    a = ap.parse_args()
    d = Path(a.artifact_dir)
    tune = json.loads((d / "tune.json").read_text()) if (d / "tune.json").exists() else {}
    bias = tune.get("bias", [0.0, 0.0, 0.0])

    with start_run(f"predict_{a.name}", artifact_dir=str(d), bias=bias) as run:
        run.add_data("test", a.test)
        probs = pd.read_parquet(d / "test_probs.parquet")
        test_ids = pd.read_csv(a.test, dtype=str)["id"]
        probs = probs.set_index("id").loc[test_ids].reset_index()  # test.csv row order
        sub = pd.DataFrame({"id": probs["id"],
                            "sentiment": apply_bias(probs[PCOLS].to_numpy(), bias)})
        out = Path("submissions/out") / f"{a.name}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        sub.to_csv(out, index=False)
        errors = validate(out, a.test)
        run.log(submission=str(out), submission_sha256=file_sha256(out), valid=not errors,
                errors=errors, pred_counts=sub["sentiment"].value_counts().to_dict())
        if errors:
            print("INVALID:", *errors, sep="\n  - ")
            sys.exit(1)
        print(f"OK {out}  label counts {sub['sentiment'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
