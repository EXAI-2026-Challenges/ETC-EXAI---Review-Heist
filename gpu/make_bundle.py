"""Data bundle for the full-harvest GPU run (code comes from git, data from this zip).

Contents (paths mirror the repo; unzip at the repo root on the GPU PC):
  data/harvest_full/harvest.parquet          old 4,094-row snapshot (the folds were fitted on it)
  data/harvest_full/harvest_4449.parquet     full harvest (old rows unchanged + 355 new)
  data/folds/folds_91f52ceff78f_s42.*        the fixed folds of the old snapshot
  data/folds/folds_<sha12>_s42.*             same folds extended to 4,449 rows
  data/artifacts/<8 dirs>                    current best blend members
  data/fresh/                                71 fresh reviews (now part of the full harvest)
  FULL.json                                  member families, baseline, paths
Usage: .venv/bin/python -m gpu.make_bundle   ->  submissions/out/full_bundle.zip
"""

import json
import shutil
import tempfile
from pathlib import Path

from model.artifacts import folds_path
from runlog import file_sha256

ROOT = Path(__file__).resolve().parents[1]
OLD_HARVEST, HARVEST = "data/harvest_full/harvest.parquet", "data/harvest_full/harvest_4449.parquet"
OLD_FOLDS = "data/folds/folds_91f52ceff78f_s42"
NEXT = json.loads((ROOT / "NEXT.json").read_text())   # the 8-member blend (from kaggle_bundle.zip)


def main() -> None:
    new_folds = str(folds_path(file_sha256(ROOT / HARVEST), 42).with_suffix(""))
    if not (ROOT / f"{new_folds}.csv").exists():
        raise SystemExit(f"{new_folds}.csv missing: run python -m model.extend_folds first")
    full = {"members": NEXT["members"], "oof_macro_f1": NEXT["oof_macro_f1"],
            "fallback_csv": NEXT["fallback_csv"], "old_harvest": OLD_HARVEST, "harvest": HARVEST,
            "folds": f"{new_folds}.csv"}
    items = [OLD_HARVEST, HARVEST, "data/fresh", *[f"{f}.{e}" for f in (OLD_FOLDS, new_folds)
                                                   for e in ("csv", "meta.json")]]
    items += [d for ds in NEXT["members"].values() for d in ds]
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "bundle"
        for it in items:
            src, out = ROOT / it, dst / it
            out.parent.mkdir(parents=True, exist_ok=True)
            (shutil.copytree if src.is_dir() else shutil.copy2)(src, out)
        (dst / "FULL.json").write_text(json.dumps(full, indent=2))
        z = shutil.make_archive(str(ROOT / "submissions/out/full_bundle"), "zip", dst)
    print(z)


if __name__ == "__main__":
    main()
