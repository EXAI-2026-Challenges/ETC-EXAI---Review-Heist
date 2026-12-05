# Prompt: Review Heist blend experiments on Kaggle (2× T4)

Copy everything below the line into the assistant that will build and run the Kaggle notebook.

A ready-made notebook implementing all of it is `kaggle/experiments.ipynb` (resumable; uploads after every 5-fold run).

---

You are running modelling experiments for a 3-class sentiment competition (negative / neutral / positive, metric **macro-F1**) on a Kaggle notebook with **2× NVIDIA T4 (16 GB each)**. The goal is to beat the current best blend **as measured by 5-fold out-of-fold (OOF) macro-F1 on fixed folds**, not by the public leaderboard (the public split is ~300 rows, noise ±0.03).

## Rules (hard constraints)
- Training data: ONLY the provided bundle (`harvest.parquet`) plus the text of `test.csv`. No other datasets, no external LLM APIs. Pretrained checkpoints from the Hugging Face Hub are allowed; log the exact model id and commit revision of every one you use.
- Never hand-edit predictions. Never use test labels (there are none).
- Keep the Kaggle dataset and notebook **private** (no sharing outside the team).
- Reproducibility: every run must keep its `runs/*.json` record (params, data sha, model revision, start/end time) and log.

## Inputs
Private Kaggle dataset `review-heist-bundle` (from `kaggle_bundle.zip`), mounted at `/kaggle/input/review-heist-bundle/`. Copy it to a writable dir and work from there:
```bash
cp -r /kaggle/input/review-heist-bundle /kaggle/working/rh && cd /kaggle/working/rh
pip install -q "transformers>=5" peft accelerate sentencepiece protobuf pyarrow
```
Layout (code runs unchanged from this root):
- `model/` — training code. `model/finetune.py` (HF fine-tune, one process per fold, writes an artifact dir), `model/baseline.py` (TF-IDF), `model/merge_folds.py` (merge 5 single-fold dirs), `model/tune.py` (blend + per-class bias tuned on OOF with nested check), `model/predict.py` (blend dir → validated submission CSV).
- `data/harvest_full/harvest.parquet` — 4,094 labelled reviews (`review_id, text, sentiment`). Languages: ~85% French/English Latin script, ~11% Arabic script, ~7% Arabizi (Darija in Latin letters with digits 3/7/9). Labels: 61% positive, 28% negative, 11% neutral. **Neutral is the bottleneck (F1 ≈ 0.55–0.58).**
- `data/folds/folds_91f52ceff78f_s42.csv` — the fixed 5 folds (StratifiedGroupKFold, near-duplicates grouped). `finetune.py` and `baseline.py` pick them up automatically when trained on this harvest file. **Never change the harvest file or the folds**: OOF from different folds cannot be blended.
- `data/kaggle/test.csv` (1,069 rows), `data/fresh/` (71 labelled reviews scraped after the snapshot; extra sanity check with `python -m model.eval_fresh <blend_dir> data/fresh/fresh_labels.parquet` after re-predicting them with `--test data/fresh/fresh_test.csv`; optional).
- `data/artifacts/<5 dirs>` + `BEST_BLEND.json` — the current best blend members (each has `oof.parquet` = id, fold, label, p_negative, p_neutral, p_positive; and `test_probs.parquet`):

| member | OOF macro-F1 |
|---|---|
| TF-IDF char/word + LR | 0.728 |
| mmBERT-base seed 42 / seed 7 (lr 3e-5) | 0.785 / 0.781 |
| XLM-R large seed 42 / seed 7 (lr 1e-5, batch 16) | 0.796 / 0.800 |
| **equal-weight blend of the 5 (baseline to beat)** | **0.8064** (public LB 0.85) |

Reproduce the baseline blend first: `python -m model.tune $(python -c "import json;print(' '.join(json.load(open('BEST_BLEND.json'))['members']))")` must print untuned OOF ≈ 0.8064.

## How to train (2 GPUs = 2 folds in parallel)
`finetune.py` defaults: 6 epochs, max_len 128, warmup 0.1, label smoothing 0.05, sqrt class weights, 2 evals/epoch, best checkpoint by macro-F1, fp16. Always pass:
`--allow-pretrained --revision auto --harvest data/harvest_full/harvest.parquet --holdout "" --folds <k>`
Run one process per fold, pinned to a GPU, two at a time:
```bash
ft() { CUDA_VISIBLE_DEVICES=$1 python -m model.finetune --allow-pretrained --revision auto \
       --harvest data/harvest_full/harvest.parquet --holdout "" --name "$2_k$3" --folds $3 "${@:4}" \
       > runs/$2_k$3.log 2>&1; }
five_fold() {  # five_fold <name> <args...>
  local n=$1; shift
  ft 0 $n 0 "$@" & ft 1 $n 1 "$@" & wait
  ft 0 $n 2 "$@" & ft 1 $n 3 "$@" & wait
  ft 0 $n 4 "$@"; wait
  python -m model.merge_folds --name $n $(for k in 0 1 2 3 4; do grep -oP '^artifacts: \K.*' runs/${n}_k$k.log; done) > runs/$n.log 2>&1
  tail -2 runs/$n.log
}
```
Each merged artifact dir is printed as `artifacts: data/artifacts/<stamp>_merge_<name>`. T4 has no bf16: use fp16 (default), or `--precision fp32` for DeBERTa-v2-family models (fp16 overflow). XLM-R large fits at batch 16, max_len 128 in fp16; add `--grad-ckpt` if you OOM. Budget: Kaggle sessions stop after 12 h, so upload results after **every** finished experiment (see Output).

## Experiments (in priority order; stop a line of work if it does not beat its baseline OOF)
1. **More seeds of XLM-R large** (`--model FacebookAI/xlm-roberta-large --lr 1e-5 --batch 16 --seeds 13`, then `--seeds 21`). Seed averaging is the most reliable gain.
2. **XLM-R large training variants**: `--epochs 8`; `--max-len 192`; `--lr 1.5e-5`; `--label-smoothing 0.1`; `--class-weight balanced` (watch neutral F1).
3. **Stronger / different encoders** (fold 0 first, full 5-fold only if fold-0 macro-F1 ≥ 0.79):
   `microsoft/mdeberta-v3-base` (`--precision fp32 --lr 2e-5`), `intfloat/multilingual-e5-large` (`--lr 1e-5 --batch 16`), `almanach/camembertav2-base` was tried locally (OOF 0.771 but weaker on holdout: low priority), `cardiffnlp/twitter-xlm-roberta-large-2022` if available, `jhu-clsp/mmBERT-base` more seeds.
4. **Task-adaptive pretraining (TAPT)** (`python -m model.tapt --model FacebookAI/xlm-roberta-large --out /kaggle/working/tapt_xlmrl`): continue MLM of `xlm-roberta-large` on all review text in `harvest.parquet` + `test.csv` (no labels; 2–3 epochs, 15% masking, lr 5e-5), save locally, then fine-tune from that checkpoint with `--model /kaggle/working/tapt_xlmrl --revision auto` (for a local dir, `auto` records `local-<sha256 of the weights>` as the revision; transformers ignores the revision for local paths).
5. **Pseudo-labelling** (only after 1–4): for validation fold *k*, take test rows where the **fold-*k* models** of your XLM-R large runs (averaged; they never trained on fold *k*) have max prob ≥ 0.95 (`python -m model.pseudo_label <fold-k dirs...> --out data/pseudo/fold<k>.parquet`), add them **only to the training part of fold *k*** (`--extra-train data/pseudo/fold<k>.parquet`, never to validation rows), retrain XLM-R large 5-fold, and compare OOF on the original rows only. Pseudo-labels from the full 5-fold blend would leak validation-row information into training and inflate OOF.
6. **Blend search** over all artifact dirs (yours + the 5 provided): `python -m model.tune <dirs...> [--weights ...]`. Choose the blend by **untuned and nested_tuned OOF**; prefer simpler/equal weights unless a weighted blend wins by > 0.003 OOF. Report the per-class F1 (neutral especially).

## Output (must do after every finished experiment)
Write results to `/kaggle/working/out/<exp_name>/`:
- `artifacts/` — the merged artifact dirs (only `oof.parquet`, `test_probs.parquet`, `holdout_probs.parquet` if any, plus the blend dirs with `tune.json`). **No model weights.**
- `runs/` — the `runs/*.json` records and `runs/*.log` logs of that experiment.
- `SUMMARY.md` — one table: experiment, args, model revision, OOF macro-F1, per-class F1, wall time; and the best blend so far (member list, OOF untuned / nested_tuned, bias).
- For the best blend, also `submission.csv` from `python -m model.predict <blend_dir> --name kaggle_best` (must print `OK`).

Upload with rclone to Google Drive. The rclone config is stored as a Kaggle **Secret** named `RCLONE_CONF` (the whole contents of the owner's `rclone.conf`, remote name `gdrive`):
```python
from kaggle_secrets import UserSecretsClient
import os, subprocess, pathlib
conf = pathlib.Path("/root/.config/rclone/rclone.conf"); conf.parent.mkdir(parents=True, exist_ok=True)
conf.write_text(UserSecretsClient().get_secret("RCLONE_CONF"))
subprocess.run("which rclone || (curl -s https://rclone.org/install.sh | bash)", shell=True, check=True)
def upload(exp):  # call after each experiment
    subprocess.run(["rclone", "copy", f"/kaggle/working/out/{exp}",
                    f"gdrive:review-heist/kaggle/{exp}", "--exclude", "*.safetensors", "--exclude", "*.bin"], check=True)
```
Never print the secret or the config. Never commit it anywhere.

## Done means
- Baseline blend reproduced (≈ 0.8064 OOF).
- Each experiment above either run or explicitly skipped with a reason, each uploaded to `gdrive:review-heist/kaggle/<exp>/` with its SUMMARY.md.
- A final `gdrive:review-heist/kaggle/FINAL/SUMMARY.md` naming the best blend (member dirs), its OOF macro-F1 vs 0.8064, per-class F1, and its validated `submission.csv`.

The team fetches results locally with `kaggle/fetch_results.sh` (rclone copy into `data/artifacts/kaggle/`) and re-blends with `model.tune`.
