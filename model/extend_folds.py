"""Extend fixed CV folds to a bigger harvest without moving any existing row.

A new harvest file has a new sha, so model.baseline.get_folds would silently refit the folds and
every existing artifact's OOF would stop being blendable. Instead: old rows keep their fold, a new
row that is a near-duplicate of an existing group joins that group's fold, and the remaining new
groups are dealt out per label to the fold that has the fewest rows of that label. The result is
saved where get_folds looks for the new harvest, so finetune.py / baseline.py pick it up.

Usage: python -m model.extend_folds [--old-folds data/folds/folds_91f52ceff78f_s42.csv]
           [--old-harvest data/harvest_full/harvest.parquet]
           [--harvest data/harvest_full/harvest_4449.parquet]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from model.artifacts import folds_path
from model.cv import check_no_leak, save_folds
from model.data import CLASSES, dedup_key, load_harvest
from runlog import file_sha256, start_run


def extend_folds(old: pd.DataFrame, old_harvest: pd.DataFrame, harvest: pd.DataFrame,
                 n_splits: int = 5) -> pd.DataFrame:
    """old: id, group, fold of old_harvest's rows -> id, group, fold of every harvest row."""
    old = old.assign(id=old["id"].astype(str))
    h = harvest.assign(id=harvest["id"].astype(str), key=harvest["text"].map(dedup_key))
    oh = old_harvest.assign(id=old_harvest["id"].astype(str))
    if h["id"].duplicated().any():
        raise ValueError("duplicate ids in the new harvest")
    missing = set(oh["id"]) - set(h["id"])
    if missing:
        raise ValueError(f"{len(missing)} old rows are missing from the new harvest")
    changed = oh.merge(h, on="id", suffixes=("_o", "_n"))
    diff = (changed["text_o"] != changed["text_n"]) | (changed["label_o"] != changed["label_n"])
    if diff.any():
        raise ValueError(f"{int(diff.sum())} old rows changed text or label: OOF not comparable")

    h = h.merge(old[["id", "group", "fold"]], on="id", how="left")
    # key -> (group, fold) of the old rows (old groups are dedup_key groups, so one fold per key)
    known = h[h["fold"].notna()].drop_duplicates("key").set_index("key")[["group", "fold"]]
    new = h["fold"].isna()
    hit = new & h["key"].isin(known.index)
    if hit.any():
        h.loc[hit, "group"] = h.loc[hit, "key"].map(known["group"]).astype(float)
        h.loc[hit, "fold"] = h.loc[hit, "key"].map(known["fold"]).astype(float)

    # remaining new rows: new groups, dealt out largest first, per majority label
    rest = h[h["fold"].isna()]
    next_group = int(old["group"].max()) + 1
    counts = {(c, k): 0 for c in CLASSES for k in range(n_splits)}
    for c, k in h.loc[h["fold"].notna(), ["label", "fold"]].itertuples(index=False):
        counts[(c, int(k))] += 1
    groups = rest.groupby("key", sort=True)
    order = sorted(groups.groups, key=lambda key: (-len(groups.groups[key]), key))
    for key in order:
        idx = groups.groups[key]
        lab = h.loc[idx, "label"].mode().iloc[0]
        k = min(range(n_splits),
                key=lambda f: (counts[(lab, f)], sum(counts[(c, f)] for c in CLASSES), f))
        h.loc[idx, "group"], h.loc[idx, "fold"] = next_group, k
        next_group += 1
        for c in h.loc[idx, "label"]:
            counts[(c, k)] += 1

    out = h[["id", "group", "fold"]].astype({"group": int, "fold": int})
    out = out.sort_values("id", kind="stable").reset_index(drop=True)
    check_no_leak(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-folds", default="data/folds/folds_91f52ceff78f_s42.csv")
    ap.add_argument("--old-harvest", default="data/harvest_full/harvest.parquet")
    ap.add_argument("--harvest", default="data/harvest_full/harvest_4449.parquet")
    ap.add_argument("--seed", type=int, default=42, help="seed in the output file name (get_folds)")
    a = ap.parse_args()
    with start_run("extend_folds", **vars(a)) as run:
        run.add_data("old_harvest", a.old_harvest)
        run.add_data("harvest", a.harvest)
        old = pd.read_csv(a.old_folds, dtype={"id": str})
        h, oh = load_harvest(a.harvest), load_harvest(a.old_harvest)
        folds = extend_folds(old, oh, h)
        sha = file_sha256(a.harvest)
        path = folds_path(sha, a.seed)
        save_folds(folds, path, {"harvest_sha256": sha, "seed": a.seed, "n_splits": 5,
                                 "extends": Path(a.old_folds).name, "old_rows": len(oh),
                                 "new_rows": len(h) - len(oh)})
        lab = h.merge(folds, on="id")
        table = pd.crosstab(lab["fold"], lab["label"])
        run.log(folds=str(path), per_fold_label_counts=table.to_dict())
        print(table)
        print(f"folds: {path}  ({len(oh)} old rows kept, {len(h) - len(oh)} new rows assigned)")


if __name__ == "__main__":
    main()
