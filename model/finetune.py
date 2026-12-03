"""T9: fine-tune a pretrained encoder per fold (run on Kaggle GPU). Writes the same artifact
layout as the baseline (oof.parquet + test_probs.parquet), so tune.py can blend them.

GATED: pretrained checkpoints are not yet confirmed as allowed. Pass --allow-pretrained only after
the mentor says yes. Pin the checkpoint with --revision <commit hash>.

Kaggle:  pip install "transformers==<pin>" "accelerate==<pin>"  (versions get logged in runs/)
Usage:   python -m model.finetune --allow-pretrained --model alger-ia/dziribert --revision <sha>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from model.artifacts import ART_DIR, save_test_probs
from model.baseline import get_folds
from model.cv import macro_f1, per_class_f1, save_oof
from model.data import CLASSES, load_harvest, load_test
from runlog import file_sha256, start_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-pretrained", action="store_true")
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True, help="commit hash, not a branch name")
    ap.add_argument("--trust-remote-code", action="store_true",
                    help="DZAIR needs this. Read its remote code at that revision first.")
    ap.add_argument("--harvest", default="data/harvest/harvest.parquet")
    ap.add_argument("--test", default="data/kaggle/test.csv")
    ap.add_argument("--fold-seed", type=int, default=42, help="must match the baseline's folds")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=0, help="0 = p95 token length, capped at 256")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    if not a.allow_pretrained:
        raise SystemExit("pretrained checkpoints not yet approved: pass --allow-pretrained only "
                         "after the mentor confirms")
    if len(a.revision) < 7:
        raise SystemExit("--revision must be a commit hash")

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

    name = a.name or f"ft_{a.model.split('/')[-1]}"
    with start_run(name, **vars(a), torch=torch.__version__,
                   transformers=transformers.__version__,
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None) as run:
        run.add_data("harvest", a.harvest)
        run.add_data("test", a.test)
        tr, te = load_harvest(a.harvest), load_test(a.test)
        folds = get_folds(tr, file_sha256(a.harvest), a.fold_seed)
        tr = tr.merge(folds[["id", "fold"]].astype({"id": str}), on="id", validate="one_to_one")
        y = tr["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()

        tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision,
                                            trust_remote_code=a.trust_remote_code)
        max_len = a.max_len or int(min(256, np.percentile(
            [len(tok(t)["input_ids"]) for t in tr["text"]], 95)))
        run.log(max_len=max_len)

        def encode(texts):
            return [tok(t, truncation=True, max_length=max_len) for t in texts]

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
            def __init__(self, *args, class_weights=None, **kw):
                super().__init__(*args, **kw)
                self.cw = class_weights

            def compute_loss(self, model, inputs, return_outputs=False, **kw):
                labels = inputs.pop("labels")
                out = model(**inputs)
                loss = nn.functional.cross_entropy(out.logits, labels,
                                                   weight=self.cw.to(out.logits.device))
                return (loss, out) if return_outputs else loss

        def metrics(ev):
            pred = np.array(CLASSES)[ev.predictions.argmax(1)]
            return {"macro_f1": macro_f1(np.array(CLASSES)[ev.label_ids], pred)}

        test_enc = encode(te["text"])
        oof = np.zeros((len(tr), 3))
        test_p = np.zeros((len(te), 3))
        fold_scores = {}
        for seed in a.seeds:
            for k in sorted(tr["fold"].unique()):
                trn, val = tr["fold"] != k, tr["fold"] == k
                counts = np.bincount(y[trn], minlength=3)
                cw = torch.tensor(len(y[trn]) / (3 * np.maximum(counts, 1)), dtype=torch.float)
                model = AutoModelForSequenceClassification.from_pretrained(
                    a.model, revision=a.revision, num_labels=3,
                    trust_remote_code=a.trust_remote_code)
                args = TrainingArguments(
                    output_dir=f"/tmp/ft/{name}/s{seed}_f{k}", seed=seed, learning_rate=a.lr,
                    num_train_epochs=a.epochs, per_device_train_batch_size=a.batch,
                    per_device_eval_batch_size=a.batch * 2, warmup_ratio=0.1,
                    weight_decay=0.01, eval_strategy="epoch", save_strategy="epoch",
                    load_best_model_at_end=True, metric_for_best_model="macro_f1",
                    save_total_limit=1, fp16=torch.cuda.is_available(), report_to=[],
                )
                trainer = WeightedTrainer(
                    model=model, args=args, class_weights=cw,
                    train_dataset=DS(encode(tr.loc[trn, "text"]), y[trn]),
                    eval_dataset=DS(encode(tr.loc[val, "text"]), y[val]),
                    data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics,
                )
                trainer.train()
                pv = torch.softmax(torch.tensor(trainer.predict(trainer.eval_dataset).predictions),
                                   -1).numpy()
                oof[val.to_numpy()] += pv / len(a.seeds)
                test_p += torch.softmax(torch.tensor(trainer.predict(DS(test_enc)).predictions),
                                        -1).numpy() / (len(a.seeds) * tr["fold"].nunique())
                fold_scores[f"s{seed}_f{k}"] = macro_f1(tr.loc[val, "label"],
                                                        np.array(CLASSES)[pv.argmax(1)])
                print(f"seed {seed} fold {k}: {fold_scores[f's{seed}_f{k}']:.4f}")

        out = ART_DIR / Path(run.path).stem
        oof_df = tr[["id", "fold", "label"]].copy()
        for j, c in enumerate(CLASSES):
            oof_df[f"p_{c}"] = oof[:, j]
        save_oof(oof_df, out / "oof.parquet")
        save_test_probs(out, te["id"], test_p)
        pred = np.array(CLASSES)[oof.argmax(1)]
        run.log(cv={"macro_f1": macro_f1(tr["label"], pred),
                    "per_class_f1": per_class_f1(tr["label"], pred),
                    "fold_macro_f1": fold_scores}, artifacts=str(out))
        print(f"OOF macro-F1 (seed-avg) {macro_f1(tr['label'], pred):.4f} -> {out}")


if __name__ == "__main__":
    main()
