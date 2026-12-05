#!/usr/bin/env bash
# Fresh-data test: same recipe/data/seeds as queue_final.sh, but predicts the reviews
# scraped AFTER the training snapshot (data/fresh), then scores them with model.eval_fresh.
set -u
cd "$(dirname "$0")/.."
source runs/queue_lib.sh
H=data/harvest_full/harvest.parquet
TEST=data/fresh/fresh_test.csv
FULL=(--harvest "$H" --holdout "" --test "$TEST")
art() { grep -oP '^artifacts: \K.*' "runs/$1.log"; }

.venv/bin/python -m model.baseline --harvest "$H" --test "$TEST" --name fresh_tfidf > runs/fresh_tfidf.log 2>&1 || exit 1
echo "$(date +%T) done fresh_tfidf"; grep -E "CV macro" runs/fresh_tfidf.log
five_fold fresh_mmbert_s42  --model jhu-clsp/mmBERT-base --lr 3e-5 --seeds 42 "${FULL[@]}" || exit 1
five_fold fresh_mmbert_s7   --model jhu-clsp/mmBERT-base --lr 3e-5 --seeds 7  "${FULL[@]}" || exit 1
five_fold fresh_xlmrl_s42   --model FacebookAI/xlm-roberta-large --lr 1e-5 --batch 16 --seeds 42 "${FULL[@]}" || exit 1
five_fold fresh_xlmrl_s7    --model FacebookAI/xlm-roberta-large --lr 1e-5 --batch 16 --seeds 7  "${FULL[@]}" || exit 1

.venv/bin/python -m model.tune "$(art fresh_tfidf)" "$(art fresh_mmbert_s42)" "$(art fresh_mmbert_s7)" \
  "$(art fresh_xlmrl_s42)" "$(art fresh_xlmrl_s7)" > runs/fresh_blend.log 2>&1 || exit 1
B=$(grep -oP '^blend dir: \K.*' runs/fresh_blend.log)
.venv/bin/python -m model.eval_fresh "$B" data/fresh/fresh_labels.parquet | tee runs/fresh_eval.log
