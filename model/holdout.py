"""Frozen holdout split: a fixed ~15% of reviews that no model ever trains or tunes on.

Membership is a pure function of the review text's dedup key (sha256 bucket), so:
  - it is stable as the crawler adds rows (old rows never move between dev and holdout),
  - near-duplicate reviews always land on the same side (no leakage into the holdout),
  - it needs no saved state to reproduce.

CV, model selection, blend weights and bias tuning all happen on dev.parquet only. The holdout
is scored once per finished model/blend, as an honest estimate of test macro-F1.

Usage: uv run python -m model.holdout [--harvest data/harvest/harvest.parquet] [--frac 0.15]
Writes data/harvest/dev.parquet, data/harvest/holdout.parquet and holdout.meta.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from model.data import CLASSES, dedup_key, load_harvest, script_mix
from runlog import file_sha256

SALT = "review-heist-holdout-v1"  # never change: changing it reshuffles the holdout


def in_holdout(text: str, frac: float = 0.15) -> bool:
    h = hashlib.sha256(f"{SALT}:{dedup_key(text)}".encode()).digest()
    return int.from_bytes(h[:8], "big") % 10_000 < round(frac * 10_000)


def split(df: pd.DataFrame, frac: float = 0.15) -> tuple[pd.DataFrame, pd.DataFrame]:
    mask = df["text"].map(lambda t: in_holdout(t, frac))
    return df[~mask].reset_index(drop=True), df[mask].reset_index(drop=True)


def _write(df: pd.DataFrame, path: Path) -> None:
    # Same columns as scraper.export, so load_harvest() reads it unchanged.
    inv = {"negative": "Negative", "neutral": "Neutral", "positive": "Positive"}
    out = df.rename(columns={"id": "review_id"}).assign(sentiment=df["label"].map(inv))
    out[["review_id", "text", "sentiment"]].to_parquet(path, index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harvest", default="data/harvest/harvest.parquet")
    ap.add_argument("--out", default="data/harvest")
    ap.add_argument("--frac", type=float, default=0.15)
    a = ap.parse_args()
    df = load_harvest(a.harvest)
    dev, hold = split(df, a.frac)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _write(dev, out / "dev.parquet")
    _write(hold, out / "holdout.parquet")

    def dist(d):
        return {c: round(float((d["label"] == c).mean()), 3) for c in CLASSES}

    meta = {
        "salt": SALT, "frac": a.frac, "source": a.harvest, "source_sha256": file_sha256(a.harvest),
        "n_total": len(df), "n_dev": len(dev), "n_holdout": len(hold),
        "label_dist": {"dev": dist(dev), "holdout": dist(hold)},
        "script_mix": {"dev": script_mix(dev["text"]), "holdout": script_mix(hold["text"])},
        "dev_sha256": file_sha256(out / "dev.parquet"),
        "holdout_sha256": file_sha256(out / "holdout.parquet"),
    }
    (out / "holdout.meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ("n_total", "n_dev", "n_holdout", "label_dist")},
                     indent=2))


if __name__ == "__main__":
    main()
