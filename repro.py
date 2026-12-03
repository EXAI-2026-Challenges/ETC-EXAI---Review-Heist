"""Build REPRODUCIBILITY.md from runs/*.json: per run its code version, data hashes, model
revision, seed, start/end time and scores, plus the commands to reproduce.

Usage: uv run python repro.py [--submitted <runs/predict_...json> ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from runlog import ROOT, RUNS_DIR, file_sha256, git_state

STEPS = """\
## Reproduce

```bash
uv sync --frozen                                   # exact versions from uv.lock
cp .env.example .env                               # fill in the team login
uv run python -m scraper.crawl                     # resumable; rerun until stop=end_of_archive
uv run python -m scraper.coverage                  # coverage vs archiveSize
uv run python -m scraper.export                    # data/harvest/harvest.{csv,jsonl,parquet}
uv run python -m model.baseline --harvest data/harvest/harvest.parquet
# (Kaggle GPU, only if pretrained models are approved)
python -m model.finetune --allow-pretrained --model <id> --revision <sha>
uv run python -m model.tune data/artifacts/<run> [data/artifacts/<run2> ...]
uv run python -m model.predict data/artifacts/<blend_dir> --name final
uv run python -m submissions.validate_submission submissions/out/final.csv \
    --test data/kaggle/test.csv
```
Check that each data file's sha256 matches the run record below before comparing scores.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submitted", nargs="*", default=[], help="run JSONs that were submitted")
    ap.add_argument("--out", default="REPRODUCIBILITY.md")
    a = ap.parse_args()
    runs = sorted(RUNS_DIR.glob("*.json"))
    g = git_state()
    lines = ["# Reproducibility record", "",
             f"- repo commit at generation: `{g['commit']}` (uncommitted changes: {g['dirty']})",
             f"- uv.lock sha256: `{file_sha256(ROOT / 'uv.lock')}`", ""]
    submitted = {Path(p).name for p in a.submitted}
    lines += ["## Runs", "",
              "| run | status | start (UTC) | end (UTC) | commit | data sha256 | params | score |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for p in runs:
        r = json.loads(p.read_text())
        data = "<br>".join(f"{k}: `{v['sha256'][:12]}`" for k, v in r.get("data", {}).items())
        params = {k: v for k, v in r.get("params", {}).items()
                  if k in ("model", "revision", "seed", "seeds", "C", "lr", "epochs", "weights",
                           "bias", "artifact_dir", "artifacts")}
        res = r.get("results", {})
        score = res.get("cv", {}).get("macro_f1") or res.get("nested_tuned") or ""
        score = f"{score:.4f}" if isinstance(score, float) else score
        commit = (r["git"]["commit"] or "none")[:10] + ("*" if r["git"]["dirty"] else "")
        name = ("**SUBMITTED** " if p.name in submitted else "") + p.stem
        lines.append(f"| {name} | {r['status']} | {r['start']} | {r['end']} | {commit} | {data} "
                     f"| `{json.dumps(params)}` | {score} |")
    lines += ["", "`*` = run made with uncommitted changes.", "", STEPS]
    Path(a.out).write_text("\n".join(lines))
    print(f"wrote {a.out} ({len(runs)} runs)")


if __name__ == "__main__":
    main()
