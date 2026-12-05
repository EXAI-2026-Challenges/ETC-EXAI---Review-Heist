"""Build the Kaggle dataset bundle for remote experiments (upload as a PRIVATE Kaggle dataset).

Contents (paths mirror the repo, so the code runs unchanged from the bundle root):
  model/ runlog.py repro.py pyproject.toml         code
  data/harvest_full/harvest.parquet                 training snapshot (same rows/ids as local runs)
  data/folds/folds_<sha>_s42.*                      the exact CV folds used locally
  data/kaggle/test.csv, sample_submission.csv       competition test
  data/fresh/                                       71 reviews scraped after the snapshot (extra check)
  data/artifacts/<5 final dirs>                     current best blend members (OOF + test probs)
  submissions/*.py                                  submission validator
Usage: .venv/bin/python kaggle/make_bundle.py   ->  submissions/out/kaggle_bundle.zip
"""
import json
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BEST = ["20261205T072125Z_full_tfidf", "20261205T074249Z_merge_full_mmbert_s42",
        "20261205T080341Z_merge_full_mmbert_s7", "20261205T085028Z_merge_full_xlmrl_s42",
        "20261205T093739Z_merge_full_xlmrl_s7"]
ITEMS = ["model", "runlog.py", "repro.py", "pyproject.toml", "kaggle",
         "data/harvest_full/harvest.parquet", "data/kaggle", "data/fresh",
         "data/folds/folds_91f52ceff78f_s42.csv", "data/folds/folds_91f52ceff78f_s42.meta.json"]
ITEMS += [f"data/artifacts/{d}" for d in BEST]
ITEMS += [str(p.relative_to(ROOT)) for p in (ROOT / "submissions").glob("*.py")]

with tempfile.TemporaryDirectory() as tmp:
    dst = Path(tmp) / "bundle"
    for it in ITEMS:
        src, out = ROOT / it, dst / it
        out.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, out, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, out)
    (dst / "BEST_BLEND.json").write_text(json.dumps(
        {"members": [f"data/artifacts/{d}" for d in BEST], "oof_macro_f1": 0.8064,
         "public_lb": 0.85}, indent=2))
    z = shutil.make_archive(str(ROOT / "submissions/out/kaggle_bundle"), "zip", dst)
print(z)
