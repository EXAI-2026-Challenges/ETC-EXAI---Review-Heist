"""T11: blend model probabilities and tune per-class biases on OOF predictions (never on test).

Bias gain is also estimated honestly: tune on 4 folds, score the 5th (nested), so we see
whether the gain survives or is just fitting OOF noise.

Usage: uv run python -m model.tune data/artifacts/<run1> [data/artifacts/<run2> ...]
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from itertools import product

import numpy as np
import pandas as pd

from model.artifacts import ART_DIR, PCOLS, load_artifact, load_holdout
from model.cv import macro_f1, per_class_f1
from model.data import CLASSES
from runlog import start_run

GRID = np.round(np.arange(-1.5, 1.51, 0.05), 2)


def blend(frames: list[pd.DataFrame], weights: list[float]) -> pd.DataFrame:
    base = frames[0][[c for c in frames[0].columns if c not in PCOLS]].copy()
    for f in frames[1:]:
        if not f["id"].astype(str).equals(base["id"].astype(str)):
            raise ValueError("artifacts don't share ids/order; same folds and test.csv?")
    w = np.asarray(weights, float) / sum(weights)
    p = sum(wi * f[PCOLS].to_numpy() for wi, f in zip(w, frames, strict=True))
    base[PCOLS] = p
    return base


def common_rows(frames: list[pd.DataFrame]) -> list[pd.DataFrame]:
    """Restrict id-sorted OOF frames to the ids every frame has (members trained on harvests of
    different sizes but on extended folds, see model.extend_folds)."""
    ids = set.intersection(*(set(f["id"].astype(str)) for f in frames))
    return [f[f["id"].astype(str).isin(ids)].reset_index(drop=True) for f in frames]


def apply_bias(p: np.ndarray, bias) -> np.ndarray:
    return np.array(CLASSES)[(np.log(np.clip(p, 1e-9, 1)) + np.asarray(bias)).argmax(1)]


def _fast_macro_f1(yi: np.ndarray, pi: np.ndarray) -> float:
    """macro-F1 on integer labels (same as sklearn with zero_division=0)."""
    k = len(CLASSES)
    cm = np.bincount(yi * k + pi, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)))


def fit_bias(p: np.ndarray, y) -> tuple[list[float], float]:
    """Grid over (negative, neutral) offsets, positive fixed at 0."""
    best, best_b = -1.0, [0.0, 0.0, 0.0]
    logp = np.log(np.clip(p, 1e-9, 1))
    yi = np.array([CLASSES.index(c) for c in y])
    for bn, bu in product(GRID, GRID):
        s = _fast_macro_f1(yi, (logp + [bn, bu, 0.0]).argmax(1))
        # prefer smaller offsets on ties, so we don't move further than needed
        smaller = abs(bn) + abs(bu) < sum(map(abs, best_b))
        if s > best + 1e-12 or (abs(s - best) <= 1e-12 and smaller):
            best, best_b = s, [float(bn), float(bu), 0.0]
    return best_b, best


def nested_bias_gain(oof: pd.DataFrame) -> dict:
    p, y, folds = oof[PCOLS].to_numpy(), oof["label"].to_numpy(), oof["fold"].to_numpy()
    pred = np.empty(len(oof), dtype=object)
    for k in np.unique(folds):
        b, _ = fit_bias(p[folds != k], y[folds != k])
        pred[folds == k] = apply_bias(p[folds == k], b)
    return {"untuned": macro_f1(y, apply_bias(p, [0, 0, 0])), "nested_tuned": macro_f1(y, pred)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("artifacts", nargs="+")
    ap.add_argument("--weights", type=float, nargs="*")
    ap.add_argument("--no-bias", action="store_true")
    ap.add_argument("--common-ids", action="store_true",
                    help="score and blend OOF on the ids all members share (test is unaffected)")
    a = ap.parse_args()
    weights = a.weights or [1.0] * len(a.artifacts)

    with start_run("tune_blend", artifacts=a.artifacts, weights=weights,
                   common_ids=a.common_ids) as run:
        loaded = [load_artifact(d) for d in a.artifacts]
        oofs = [o.sort_values("id").reset_index(drop=True) for o, _ in loaded]
        if a.common_ids:
            oofs = common_rows(oofs)
            print(f"common ids: {len(oofs[0])} OOF rows")
        tests = [t.sort_values("id").reset_index(drop=True) for _, t in loaded]
        for d, o in zip(a.artifacts, oofs, strict=True):
            score = macro_f1(o["label"], apply_bias(o[PCOLS].to_numpy(), [0, 0, 0]))
            print(f"{d}: OOF macro-F1 {score:.4f}")
        oof, test = blend(oofs, weights), blend(tests, weights)
        nested = nested_bias_gain(oof)
        bias, tuned_in_sample = ([0.0, 0.0, 0.0], nested["untuned"]) if a.no_bias else \
            fit_bias(oof[PCOLS].to_numpy(), oof["label"].to_numpy())
        if not a.no_bias and nested["nested_tuned"] <= nested["untuned"]:
            print("bias tuning does not help out-of-fold -> using zero bias")
            bias = [0.0, 0.0, 0.0]
        out = ART_DIR / f"blend_{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
        out.mkdir(parents=True, exist_ok=True)
        oof.to_parquet(out / "oof.parquet", index=False)
        test.to_parquet(out / "test_probs.parquet", index=False)
        spec = {"artifacts": a.artifacts, "weights": weights, "bias": bias, "oof_rows": len(oof),
                "bias_order": CLASSES, **nested, "tuned_in_sample": tuned_in_sample}
        holds = [load_holdout(d) for d in a.artifacts]
        if all(h is not None for h in holds):
            hold = blend([h.sort_values("id").reset_index(drop=True) for h in holds], weights)
            hold.to_parquet(out / "holdout_probs.parquet", index=False)
            hp, hy = hold[PCOLS].to_numpy(), hold["label"].to_numpy()
            spec["holdout"] = {  # bias was fit on OOF only; holdout is scored, never tuned on
                "n": len(hold),
                "macro_f1_untuned": macro_f1(hy, apply_bias(hp, [0, 0, 0])),
                "macro_f1_with_bias": macro_f1(hy, apply_bias(hp, bias)),
                "per_class_f1_with_bias": per_class_f1(hy, apply_bias(hp, bias)),
            }
        elif any(h is not None for h in holds):
            print("holdout skipped: not every artifact has holdout_probs.parquet")
        (out / "tune.json").write_text(json.dumps(spec, indent=2))
        run.log(**spec, out=str(out))
        print(json.dumps(spec, indent=2))
        print(f"blend dir: {out}")


if __name__ == "__main__":
    main()
