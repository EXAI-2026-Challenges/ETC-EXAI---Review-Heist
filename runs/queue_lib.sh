# Shared helpers for the training queues (source me). One process per fold, GPU-free guard.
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

run() {  # run <name> <finetune args...>
  local name=$1; shift; gpu_free || return 1; echo "$(date +%T) start $name"
  "${FT[@]}" --name "$name" "$@" > "runs/$name.log" 2>&1; local rc=$?
  echo "$(date +%T) end $name exit=$rc"; return $rc
}

five_fold() {  # five_fold <name> <finetune args...> : 5 single-fold processes, then merge
  local name=$1; shift; local dirs=()
  for k in 0 1 2 3 4; do
    run "${name}_k$k" "$@" --folds "$k" || return 1
    dirs+=("$(grep -oP '^artifacts: \K.*' "runs/${name}_k$k.log")")
  done
  .venv/bin/python -m model.merge_folds --name "$name" "${dirs[@]}" > "runs/$name.log" 2>&1
  echo "$(date +%T) merged $name"; tail -3 "runs/$name.log"
}
