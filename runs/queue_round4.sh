#!/usr/bin/env bash
# Round 4: second seed of the two best models (mmBERT, XLM-R large) for seed averaging.
set -u
cd "$(dirname "$0")/.."
source runs/queue_lib.sh
five_fold mmbert_5f_s7     --model jhu-clsp/mmBERT-base --lr 3e-5 --seeds 7
five_fold xlmr_large_5f_s7 --model FacebookAI/xlm-roberta-large --lr 1e-5 --batch 16 --seeds 7
