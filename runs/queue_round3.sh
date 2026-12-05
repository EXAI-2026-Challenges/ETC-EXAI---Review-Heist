#!/usr/bin/env bash
# Round 3: full 5-fold runs of the round-2 winners on the dev split (holdout scored).
set -u
cd "$(dirname "$0")/.."
source runs/queue_lib.sh

five_fold mmbert_5f       --model jhu-clsp/mmBERT-base --lr 3e-5
five_fold camembertav2_5f --model almanach/camembertav2-base --lr 3e-5 --precision fp32
five_fold xlmr_large_5f   --model FacebookAI/xlm-roberta-large --lr 1e-5 --batch 16
