"""Nested family-weight search for the blend (OOF only, never test).

Members are grouped into families (e.g. all XLM-R large seeds); a family's probability is the mean
of its members. Family weights come from a small grid. The honest score is NESTED: weights picked
on 4 folds, scored on the 5th. The weighted blend is used only if that nested score beats the
equal-weight blend of all members by more than --min-gain; otherwise equal weights.

Usage:
  python -m model.blend_search --family tfidf=data/artifacts/a --family xlmrl=data/artifacts/b,... \
      [--grid 0 0.5 1 1.5 2] [--min-gain 0.002] [--out data/blend_search.json]
Then: python -m model.tune <members> --weights <weights>   (both listed in the output JSON)
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from model.artifacts import PCOLS, load_artifact
from model.data import CLASSES
from model.tune import _fast_macro_f1, common_rows
from runlog import start_run


def load_families(specs: list[str]) -> dict[str, list[str]]:
    fams: dict[str, list[str]] = {}
    for spec in specs:
        name, _, dirs = spec.partition("=")
        if not name or not dirs:
            raise SystemExit(f"--family needs name=dir1,dir2: {spec!r}")
        fams.setdefault(name, []).extend(d for d in dirs.split(",") if d)
    return fams


def search(fams: dict[str, list[str]], grid: list[float], min_gain: float,
           common_ids: bool = False) -> dict:
    members = [d for ds in fams.values() for d in ds]
    oofs = {d: load_artifact(d)[0].sort_values("id").reset_index(drop=True) for d in members}
    if common_ids:
        oofs = dict(zip(members, common_rows([oofs[d] for d in members]), strict=True))
    ids = oofs[members[0]]["id"].astype(str).to_numpy()
    for d in members[1:]:
        if not (oofs[d]["id"].astype(str).to_numpy() == ids).all():
            raise SystemExit(f"{d}: OOF ids differ (other folds or harvest?)")
    y = np.array([CLASSES.index(c) for c in oofs[members[0]]["label"]])
    fold = oofs[members[0]]["fold"].to_numpy()
    P = {d: oofs[d][PCOLS].to_numpy() for d in members}
    F = [np.mean([P[d] for d in ds], 0) for ds in fams.values()]

    def score(w, mask):
        p = sum(wi * f for wi, f in zip(w, F, strict=True))
        return _fast_macro_f1(y[mask], p[mask].argmax(1))

    combos = [w for w in product(grid, repeat=len(F)) if sum(w) > 0]
    everything = np.ones(len(y), bool)

    def best(mask):  # ties -> the combo closest to equal weights, so we don't move needlessly
        return max(combos, key=lambda w: (score(w, mask), -np.ptp(np.asarray(w) / max(w))))

    pred = np.empty(len(y), int)
    for k in np.unique(fold):
        w = best(fold != k)
        pred[fold == k] = sum(wi * f for wi, f in zip(w, F, strict=True))[fold == k].argmax(1)
    nested = _fast_macro_f1(y, pred)
    equal = _fast_macro_f1(y, np.mean([P[d] for d in members], 0).argmax(1))
    w_all = best(everything)
    use = nested > equal + min_gain
    if use:
        weights = {d: w / len(ds) for w, ds in zip(w_all, fams.values(), strict=True) for d in ds}
        weights = {d: w for d, w in weights.items() if w > 0}
    else:
        weights = dict.fromkeys(members, 1.0)
    return {"mode": "weighted" if use else "equal", "oof_rows": len(y), "equal": equal,
            "nested_weighted": nested,
            "in_sample_weighted": score(w_all, everything), "min_gain": min_gain,
            "family_weights": dict(zip(fams, map(float, w_all), strict=True)), "families": fams,
            "members": list(weights), "weights": [round(float(w), 6) for w in weights.values()]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", action="append", required=True, help="name=dir1,dir2,...")
    ap.add_argument("--grid", type=float, nargs="+", default=[0, 0.5, 1, 1.5, 2])
    ap.add_argument("--min-gain", type=float, default=0.002)
    ap.add_argument("--out", default="data/blend_search.json")
    ap.add_argument("--common-ids", action="store_true",
                    help="search on the OOF ids all members share (members on extended folds)")
    a = ap.parse_args()
    fams = load_families(a.family)
    with start_run("blend_search", families=fams, grid=a.grid, min_gain=a.min_gain,
                   common_ids=a.common_ids) as run:
        res = search(fams, a.grid, a.min_gain, a.common_ids)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2))
        run.log(**res)
        print(f"equal {res['equal']:.4f}  nested-weighted {res['nested_weighted']:.4f}  "
              f"in-sample-weighted {res['in_sample_weighted']:.4f}  -> {res['mode']}")
        print("family weights", res["family_weights"])
        print(f"blend search: {a.out}")


if __name__ == "__main__":
    main()
