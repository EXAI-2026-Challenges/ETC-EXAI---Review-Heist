#!/usr/bin/env bash
# Pull Kaggle experiment results from Google Drive into data/artifacts/kaggle/ (rclone remote "gdrive").
# Layout on Drive (written by the Kaggle notebook):
#   gdrive:review-heist/kaggle/<exp>/artifacts/<artifact dirs with oof.parquet + test_probs.parquet>
#   gdrive:review-heist/kaggle/<exp>/runs/*.json|*.log   and   <exp>/SUMMARY.md
set -euo pipefail
cd "$(dirname "$0")/.."
REMOTE=${REMOTE:-gdrive:review-heist/kaggle}
mkdir -p data/artifacts/kaggle
rclone copy "$REMOTE" data/artifacts/kaggle --exclude "*.safetensors" --exclude "*.bin" --progress
echo; echo "== summaries"; for s in data/artifacts/kaggle/*/SUMMARY.md; do echo "--- $s"; cat "$s"; done
echo; echo "== artifact dirs (blend with: .venv/bin/python -m model.tune <dirs...>)"
find data/artifacts/kaggle -name oof.parquet -printf '%h\n' | sort
