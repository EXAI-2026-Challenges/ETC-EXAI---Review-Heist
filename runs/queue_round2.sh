#!/usr/bin/env bash
# Round 2 queue. One process per fold (clean VRAM each time on ROCm), then merge_folds.
# Order: 5-fold XLM-T, fold-0 + holdout checks of new candidates (French / multilingual
# encoders and a Qwen LoRA classifier), then 5-fold DziriBERT.
# Logs: runs/<name>.log ; artifact dirs are printed as "artifacts: <dir>" in each log.
set -u
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
FT=(.venv/bin/python -m model.finetune --allow-pretrained --revision auto)

gpu_free() {  # wait until <1 GB VRAM is used, so a stray process never shares the GPU
  for _ in $(seq 60); do
    used=$(rocm-smi --showmeminfo vram 2>/dev/null | grep -oP 'Total Used Memory \(B\): \K[0-9]+')
    [ "${used:-0}" -lt 1000000000 ] && return 0
    sleep 10
  done
  echo "GPU still busy (${used} B used), aborting"; return 1
}

run() { local name=$1; shift; gpu_free || return 1; echo "$(date +%T) start $name"
  "${FT[@]}" --name "$name" "$@" > "runs/$name.log" 2>&1; local rc=$?
  echo "$(date +%T) end $name exit=$rc"; return $rc; }

five_fold() {  # five_fold <name> <finetune args...>
  local name=$1; shift; local dirs=()
  for k in 0 1 2 3 4; do
    run "${name}_k$k" "$@" --folds "$k" || return 1
    dirs+=("$(grep -oP '^artifacts: \K.*' "runs/${name}_k$k.log")")
  done
  .venv/bin/python -m model.merge_folds --name "$name" "${dirs[@]}" > "runs/$name.log" 2>&1
  echo "$(date +%T) merged $name"; tail -3 "runs/$name.log"
}

five_fold xlmt_sent_5f --model cardiffnlp/twitter-xlm-roberta-base-sentiment
run camembertav2_f0 --model almanach/camembertav2-base --folds 0 --lr 3e-5 --precision fp32
run mmbert_f0      --model jhu-clsp/mmBERT-base --folds 0 --lr 3e-5
run xlmr_large_f0  --model FacebookAI/xlm-roberta-large --folds 0 --lr 1e-5 --batch 16
run qwen25_15b_lora_f0 --model Qwen/Qwen2.5-1.5B --folds 0 --lora-r 16 --lora-alpha 32 \
    --lr 1e-4 --epochs 3 --batch 8 --grad-ckpt
five_fold dziribert_5f --model alger-ia/dziribert
