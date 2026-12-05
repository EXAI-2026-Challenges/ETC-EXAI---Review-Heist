"""Fine-tune a pretrained encoder per CV fold (local GPU, ROCm or CUDA). Writes the same artifact
layout as the baseline (oof.parquet + test_probs.parquet [+ holdout_probs.parquet]), so
tune.py can blend them.

Pretrained checkpoints were approved by the mentor on 2026-12-05. --allow-pretrained is kept as
an explicit acknowledgement. Pin the checkpoint with --revision <commit hash> (or "auto" to
resolve and log the current hash).

Recipe (see reports/Multilingual review sentiment SOTA.md): plain/mildly weighted CE + label
smoothing, LR ~2e-5, linear warmup/decay, 6-8 epochs, eval every half epoch, keep best by fold
macro-F1, fp16. Bias tuning for neutral happens later in tune.py, on OOF only.

Quick architecture check (one fold, holdout scored):
  uv run python -m model.finetune --allow-pretrained --revision auto --folds 0 \
      --model cardiffnlp/twitter-xlm-roberta-base-sentiment
  (defaults: --harvest data/harvest/dev.parquet --holdout data/harvest/holdout.parquet)
Full run: drop --folds.

On RX 6750 XT (gfx1031) export HSA_OVERRIDE_GFX_VERSION=10.3.0 first (set below if unset).
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np

from model.artifacts import ART_DIR, save_holdout_probs, save_test_probs
from model.baseline import get_folds
from model.cv import macro_f1, per_class_f1, save_oof
from model.data import CLASSES, load_harvest, load_test
from runlog import file_sha256, start_run

os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")  # gfx1031 -> gfx1030 kernels
os.environ.setdefault("ROCBLAS_USE_HIPBLASLT", "0")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def class_weights(y: np.ndarray, mode: str) -> np.ndarray:
    counts = np.maximum(np.bincount(y, minlength=len(CLASSES)), 1).astype(float)
    if mode == "none":
        return np.ones(len(CLASSES))
    w = len(y) / (len(CLASSES) * counts)
    return np.sqrt(w) if mode == "sqrt" else w


def lora_model(a, tok):
    """Decoder LLM + classification head, LoRA on all linear layers (Kaggle-winner recipe).
    Frozen base in fp16 to fit 12 GB; LoRA weights and the score head stay fp32, so AMP's
    grad scaler works and small updates don't underflow."""
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[a.precision]
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, revision=a.revision, num_labels=3, dtype=dtype,
        trust_remote_code=a.trust_remote_code)
    model.config.pad_token_id = tok.pad_token_id
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=a.lora_r, lora_alpha=a.lora_alpha,
                     lora_dropout=0.05, target_modules="all-linear")
    model = get_peft_model(model, cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-pretrained", action="store_true")
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True, help='commit hash, or "auto" to resolve+log it')
    ap.add_argument("--trust-remote-code", action="store_true",
                    help="DZAIR needs this. Read its remote code at that revision first.")
    ap.add_argument("--harvest", default="data/harvest/dev.parquet")
    ap.add_argument("--holdout", default="data/harvest/holdout.parquet",
                    help='frozen holdout parquet, or "" to skip')
    ap.add_argument("--test", default="data/kaggle/test.csv")
    ap.add_argument("--extra-train", default=None,
                    help="parquet/csv (id, text, sentiment) added to the TRAINING part of every "
                         "fold only, never validation (pseudo-labels); OOF stays on harvest rows")
    ap.add_argument("--drop-ids", default=None,
                    help="csv with an id column (likely-mislabelled rows): removed from every "
                         "fold's TRAINING part only, never validation; OOF stays on all rows")
    ap.add_argument("--fold-seed", type=int, default=42, help="must match the baseline's folds")
    ap.add_argument("--folds", type=int, nargs="*", default=None,
                    help="subset of folds to train (quick architecture check); default all")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--warmup", type=float, default=0.1, help="fraction of total steps")
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--class-weight", choices=["none", "sqrt", "balanced"], default="sqrt")
    ap.add_argument("--evals-per-epoch", type=int, default=2)
    ap.add_argument("--precision", choices=["fp16", "bf16", "fp32"], default="fp16",
                    help="fp32 for DeBERTa-v2/v3 models (fp16 overflow -> NaN loss)")
    ap.add_argument("--lora-r", type=int, default=0,
                    help="LoRA rank for decoder LLM classifiers (Qwen etc.); 0 = full fine-tune")
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (saves VRAM)")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    if not a.allow_pretrained:
        raise SystemExit("pass --allow-pretrained (mentor approved pretrained checkpoints)")

    import torch
    import transformers
    from torch import nn
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    if a.revision == "auto" and Path(a.model).is_dir():
        # local checkpoint (e.g. task-adaptive pretraining): pin it by a hash of its weights
        import hashlib

        h = hashlib.sha256()
        for f in sorted(Path(a.model).glob("*.safetensors")) + sorted(Path(a.model).glob("*.bin")):
            h.update(f.read_bytes())
        a.revision = "local-" + h.hexdigest()[:16]
    elif a.revision == "auto":
        from huggingface_hub import HfApi

        a.revision = HfApi().model_info(a.model).sha
    if len(a.revision) < 7:
        raise SystemExit("--revision must be a commit hash")

    name = a.name or f"ft_{a.model.split('/')[-1]}"
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    params = {k: v for k, v in vars(a).items() if k != "name"}
    with start_run(name, **params, torch=torch.__version__,
                   transformers=transformers.__version__, gpu=gpu) as run:
        run.add_data("harvest", a.harvest)
        run.add_data("test", a.test)
        tr, te = load_harvest(a.harvest), load_test(a.test)
        ho = load_harvest(a.holdout) if a.holdout else None
        if ho is not None:
            run.add_data("holdout", a.holdout)
            leak = set(ho["id"]) & set(tr["id"])
            if leak:
                raise SystemExit(f"{len(leak)} holdout ids are also in the training harvest")
        ex = load_harvest(a.extra_train) if a.extra_train else None
        if ex is not None:
            run.add_data("extra_train", a.extra_train)
            if set(ex["id"]) & set(tr["id"]):
                raise SystemExit("--extra-train ids overlap the harvest (validation leak)")
            ex_y = ex["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
            print(f"extra training rows per fold: {len(ex)} {ex['label'].value_counts().to_dict()}")
        drop = set()
        if a.drop_ids:
            import pandas as pd

            run.add_data("drop_ids", a.drop_ids)
            drop = set(pd.read_csv(a.drop_ids, dtype=str)["id"])
            print(f"dropping {len(drop & set(tr['id']))} flagged rows from training folds")
        folds = get_folds(tr, file_sha256(a.harvest), a.fold_seed)
        tr = tr.merge(folds[["id", "fold"]].astype({"id": str}), on="id", validate="one_to_one")
        y = tr["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
        run_folds = sorted(tr["fold"].unique()) if a.folds is None else sorted(a.folds)

        tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision,
                                            trust_remote_code=a.trust_remote_code)
        if tok.pad_token is None:  # decoder LLMs (Qwen/Llama) may ship without a pad token
            tok.pad_token = tok.eos_token
        lens =[len(tok(t)["input_ids"]) for t in tr["text"]]
        run.log(max_len=a.max_len, token_len_p95=float(np.percentile(lens, 95)),
                truncated_share=float(np.mean(np.array(lens) > a.max_len)), model_sha=a.revision)
        print(f"model {a.model}@{a.revision[:10]}  gpu={gpu}  max_len={a.max_len} "
              f"(p95 tokens {np.percentile(lens, 95):.0f}, "
              f"{np.mean(np.array(lens) > a.max_len):.1%} truncated)")

        def encode(texts):
            return [tok(t, truncation=True, max_length=a.max_len) for t in texts]

        class DS(torch.utils.data.Dataset):
            def __init__(self, enc, labels=None):
                self.enc, self.labels = enc, labels

            def __len__(self):
                return len(self.enc)

            def __getitem__(self, i):
                item = dict(self.enc[i])
                if self.labels is not None:
                    item["labels"] = int(self.labels[i])
                return item

        class WeightedTrainer(Trainer):
            def __init__(self, *args, class_weights=None, smoothing=0.0, **kw):
                super().__init__(*args, **kw)
                self.cw, self.smoothing = class_weights, smoothing

            def compute_loss(self, model, inputs, return_outputs=False, **kw):
                labels = inputs.pop("labels")
                out = model(**inputs)
                loss = nn.functional.cross_entropy(
                    out.logits.float(), labels, weight=self.cw.to(out.logits.device),
                    label_smoothing=self.smoothing)
                return (loss, out) if return_outputs else loss

        def metrics(ev):
            pred = np.array(CLASSES)[ev.predictions.argmax(1)]
            return {"macro_f1": macro_f1(np.array(CLASSES)[ev.label_ids], pred)}

        def probs(trainer, ds):
            logits = trainer.predict(ds).predictions
            return torch.softmax(torch.tensor(logits, dtype=torch.float32), -1).numpy()

        test_ds = DS(encode(te["text"]))
        ho_ds = DS(encode(ho["text"])) if ho is not None else None
        n_models = len(a.seeds) * len(run_folds)
        oof = np.zeros((len(tr), 3))
        test_p = np.zeros((len(te), 3))
        ho_p = np.zeros((len(ho), 3)) if ho is not None else None
        fold_scores, timings = {}, {}
        ckpt_root = Path("data/ckpt") / name
        for seed in a.seeds:
            for k in run_folds:
                t0 = time.time()
                trn, val = (tr["fold"] != k).to_numpy(), (tr["fold"] == k).to_numpy()
                trn = trn & ~tr["id"].isin(drop).to_numpy()
                trn_text, trn_y = list(tr.loc[trn, "text"]), y[trn]
                if ex is not None:
                    trn_text, trn_y = trn_text + list(ex["text"]), np.concatenate([trn_y, ex_y])
                cw = torch.tensor(class_weights(trn_y, a.class_weight), dtype=torch.float)
                if a.lora_r > 0:
                    model = lora_model(a, tok)
                else:
                    model = AutoModelForSequenceClassification.from_pretrained(
                        a.model, revision=a.revision, num_labels=3,
                        trust_remote_code=a.trust_remote_code)
                    if a.grad_ckpt:
                        model.gradient_checkpointing_enable(
                            gradient_checkpointing_kwargs={"use_reentrant": False})
                steps_per_epoch = math.ceil(len(trn_y) / a.batch)
                eval_every = max(1, steps_per_epoch // a.evals_per_epoch)
                out_dir = ckpt_root / f"s{seed}_f{k}"
                args = TrainingArguments(
                    output_dir=str(out_dir), seed=seed, learning_rate=a.lr,
                    num_train_epochs=a.epochs, per_device_train_batch_size=a.batch,
                    per_device_eval_batch_size=a.batch * 2,
                    warmup_steps=int(a.warmup * steps_per_epoch * a.epochs),
                    lr_scheduler_type="linear", weight_decay=0.01,
                    eval_strategy="steps", eval_steps=eval_every, save_strategy="steps",
                    save_steps=eval_every, save_only_model=True, save_total_limit=1,
                    load_best_model_at_end=True, metric_for_best_model="macro_f1",
                    greater_is_better=True, report_to=[],
                    fp16=bool(gpu) and a.precision == "fp16",
                    bf16=bool(gpu) and a.precision == "bf16",
                    logging_steps=eval_every, disable_tqdm=True, dataloader_num_workers=2,
                )
                trainer = WeightedTrainer(
                    model=model, args=args, class_weights=cw, smoothing=a.label_smoothing,
                    train_dataset=DS(encode(trn_text), trn_y),
                    eval_dataset=DS(encode(tr.loc[val, "text"]), y[val]),
                    data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics,
                )
                trainer.train()
                pv = probs(trainer, trainer.eval_dataset)
                oof[val] += pv / len(a.seeds)
                test_p += probs(trainer, test_ds) / n_models
                if ho_ds is not None:
                    ho_p += probs(trainer, ho_ds) / n_models
                key = f"s{seed}_f{k}"
                fold_scores[key] = macro_f1(tr.loc[val, "label"], np.array(CLASSES)[pv.argmax(1)])
                timings[key] = round(time.time() - t0, 1)
                print(f"seed {seed} fold {k}: macro-F1 {fold_scores[key]:.4f}  "
                      f"best step {trainer.state.best_global_step}  ({timings[key]:.0f}s)",
                      flush=True)
                # Free this fold's model + optimizer state before the next fold, or VRAM leaks
                # across folds (XLM-R base OOMed on fold 1 of a 12 GB card without this).
                trainer.accelerator.free_memory()
                trainer.model = trainer.model_wrapped = trainer.optimizer = None
                trainer.lr_scheduler = None
                del trainer, model
                gc.collect()
                torch.cuda.empty_cache()
                run.log(**{f"vram_after_{key}_mb":
                           round(torch.cuda.memory_allocated() / 2**20) if gpu else None})
                shutil.rmtree(out_dir, ignore_errors=True)

        out = ART_DIR / Path(run.path).stem
        done = tr["fold"].isin(run_folds).to_numpy()
        oof_df = tr.loc[done, ["id", "fold", "label"]].copy()
        for j, c in enumerate(CLASSES):
            oof_df[f"p_{c}"] = oof[done, j]
        save_oof(oof_df, out / "oof.parquet")
        save_test_probs(out, te["id"], test_p)
        pred = np.array(CLASSES)[oof[done].argmax(1)]
        result = {"cv": {"macro_f1": macro_f1(oof_df["label"], pred),
                         "per_class_f1": per_class_f1(oof_df["label"], pred),
                         "folds": run_folds, "fold_macro_f1": fold_scores},
                  "timings_s": timings}
        print(f"OOF macro-F1 (folds {run_folds}) {result['cv']['macro_f1']:.4f}  "
              f"per-class {result['cv']['per_class_f1']}")
        if ho is not None:
            save_holdout_probs(out, ho["id"], ho["label"], ho_p)
            ph = np.array(CLASSES)[ho_p.argmax(1)]
            result["holdout"] = {"macro_f1": macro_f1(ho["label"], ph),
                                 "per_class_f1": per_class_f1(ho["label"], ph), "n": len(ho)}
            print(f"HOLDOUT macro-F1 {result['holdout']['macro_f1']:.4f}  "
                  f"per-class {result['holdout']['per_class_f1']}")
        run.log(**result, artifacts=str(out))
        print(f"artifacts: {out}")


if __name__ == "__main__":
    main()
