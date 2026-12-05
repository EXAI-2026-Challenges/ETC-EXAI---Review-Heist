"""Task-adaptive pretraining: continue masked-LM training of an encoder on the review texts
(harvest + test, no labels), then fine-tune from the saved dir with
  python -m model.finetune --model <out> --revision auto ...   (auto -> local-<weights sha>)

Usage: python -m model.tapt --model FacebookAI/xlm-roberta-large --out /kaggle/working/tapt_xlmrl
Uses only text the competition rules allow (harvest.parquet + test.csv); labels are never read.
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default="auto")
    ap.add_argument("--harvest", default="data/harvest_full/harvest.parquet")
    ap.add_argument("--test", default="data/kaggle/test.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--mlm-prob", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--precision", choices=["fp16", "bf16", "fp32"], default="fp16")
    a = ap.parse_args()

    import torch
    import transformers
    from transformers import (
        AutoModelForMaskedLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    from model.data import load_harvest, load_test
    from runlog import start_run

    if a.revision == "auto":
        from huggingface_hub import HfApi

        a.revision = HfApi().model_info(a.model).sha
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    with start_run(f"tapt_{a.model.split('/')[-1]}", **vars(a), torch=torch.__version__,
                   transformers=transformers.__version__, gpu=gpu) as run:
        run.add_data("harvest", a.harvest)
        run.add_data("test", a.test)
        texts = list(load_harvest(a.harvest)["text"]) + list(load_test(a.test)["text"])
        texts = sorted({t for t in map(str, texts) if t.strip()})  # dedup, labels unused
        tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
        enc = [tok(t, truncation=True, max_length=a.max_len,
                   return_special_tokens_mask=True) for t in texts]
        model = AutoModelForMaskedLM.from_pretrained(a.model, revision=a.revision)
        args = TrainingArguments(
            output_dir=f"{a.out}_ckpt", seed=a.seed, learning_rate=a.lr,
            num_train_epochs=a.epochs, per_device_train_batch_size=a.batch,
            warmup_ratio=0.06, weight_decay=0.01, lr_scheduler_type="linear",
            save_strategy="no", logging_steps=50, report_to=[], disable_tqdm=True,
            fp16=bool(gpu) and a.precision == "fp16", bf16=bool(gpu) and a.precision == "bf16",
        )
        coll = DataCollatorForLanguageModeling(tok, mlm_probability=a.mlm_prob)
        trainer = Trainer(model=model, args=args, train_dataset=enc, data_collator=coll)
        res = trainer.train()
        trainer.save_model(a.out)
        tok.save_pretrained(a.out)
        run.log(n_texts=len(texts), train_loss=res.training_loss, out=a.out)
        print(f"TAPT done: {len(texts)} texts, loss {res.training_loss:.4f}")
        print(f"tapt model: {a.out}")


if __name__ == "__main__":
    main()
