#!/usr/bin/env bash
# Final: retrain the chosen blend (TF-IDF + mmBERT x2 seeds + XLM-R large x2 seeds) on ALL
# harvested data (dev + holdout, frozen snapshot data/harvest_full), 5-fold cross-fit:
# every fold model sees 80% of all data; test probs are averaged over the 5 folds.
set -u
cd "$(dirname "$0")/.."
source runs/queue_lib.sh
H=data/harvest_full/harvest.parquet
FULL=(--harvest "$H" --holdout "")
art() { grep -oP '^artifacts: \K.*' "runs/$1.log"; }

.venv/bin/python -m model.baseline --harvest "$H" --name full_tfidf > runs/full_tfidf.log 2>&1 || exit 1
echo "$(date +%T) done full_tfidf"; grep -E "CV macro" runs/full_tfidf.log
five_fold full_mmbert_s42  --model jhu-clsp/mmBERT-base --lr 3e-5 --seeds 42 "${FULL[@]}" || exit 1
five_fold full_mmbert_s7   --model jhu-clsp/mmBERT-base --lr 3e-5 --seeds 7  "${FULL[@]}" || exit 1
five_fold full_xlmrl_s42   --model FacebookAI/xlm-roberta-large --lr 1e-5 --batch 16 --seeds 42 "${FULL[@]}" || exit 1
five_fold full_xlmrl_s7    --model FacebookAI/xlm-roberta-large --lr 1e-5 --batch 16 --seeds 7  "${FULL[@]}" || exit 1

.venv/bin/python -m model.tune "$(art full_tfidf)" "$(art full_mmbert_s42)" "$(art full_mmbert_s7)" \
  "$(art full_xlmrl_s42)" "$(art full_xlmrl_s7)" > runs/full_blend.log 2>&1 || exit 1
B=$(grep -oP '^blend dir: \K.*' runs/full_blend.log)
.venv/bin/python -m model.predict "$B" --name final_full_blend > runs/full_predict.log 2>&1 || exit 1
echo "$(date +%T) final submission"; tail -2 runs/full_predict.log
