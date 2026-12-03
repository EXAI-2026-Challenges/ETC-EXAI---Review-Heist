"""T10 (optional): frozen BGE-M3 sentence embeddings + logistic regression, per fold.
GATED like finetune.py: needs --allow-pretrained after mentor approval, and a pinned --revision.

Usage: python -m model.embed_lr --allow-pretrained --revision <sha> [--model BAAI/bge-m3]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from model.artifacts import ART_DIR, save_test_probs
from model.baseline import get_folds
from model.cv import run_cv, save_oof
from model.data import CLASSES, load_harvest, load_test
from runlog import file_sha256, start_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-pretrained", action="store_true")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--revision", required=True)
    ap.add_argument("--harvest", default="data/harvest/harvest.parquet")
    ap.add_argument("--test", default="data/kaggle/test.csv")
    ap.add_argument("--fold-seed", type=int, default=42)
    ap.add_argument("--C", type=float, default=1.0)
    a = ap.parse_args()
    if not a.allow_pretrained:
        raise SystemExit("pretrained checkpoints not yet approved (see plan section 2)")

    import sentence_transformers
    from sentence_transformers import SentenceTransformer

    with start_run("embed_bge_m3_lr", **vars(a),
                   sentence_transformers=sentence_transformers.__version__) as run:
        run.add_data("harvest", a.harvest)
        run.add_data("test", a.test)
        tr, te = load_harvest(a.harvest), load_test(a.test)
        folds = get_folds(tr, file_sha256(a.harvest), a.fold_seed)
        enc = SentenceTransformer(a.model, revision=a.revision)
        emb = dict(zip(tr["id"], enc.encode(tr["text"].tolist(), batch_size=32,
                                            normalize_embeddings=True, show_progress_bar=True),
                       strict=True))
        te_emb = enc.encode(te["text"].tolist(), batch_size=32, normalize_embeddings=True)
        text_to_id = dict(zip(tr["text"], tr["id"], strict=False))

        def fit_predict(xt, yt, xv):
            Xt = np.stack([emb[text_to_id[t]] for t in xt])
            Xv = np.stack([emb[text_to_id[t]] for t in xv])
            m = LogisticRegression(C=a.C, max_iter=3000, class_weight="balanced").fit(Xt, yt)
            return m.predict_proba(Xv)[:, [list(m.classes_).index(c) for c in CLASSES]]

        oof, scores = run_cv(tr["id"], tr["text"], tr["label"], folds, fit_predict)
        full = LogisticRegression(C=a.C, max_iter=3000, class_weight="balanced").fit(
            np.stack([emb[i] for i in tr["id"]]), tr["label"])
        out = ART_DIR / Path(run.path).stem
        save_oof(oof, out / "oof.parquet")
        save_test_probs(out, te["id"], full.predict_proba(te_emb)[
            :, [list(full.classes_).index(c) for c in CLASSES]])
        run.log(cv=scores, artifacts=str(out))
        print(f"OOF macro-F1 {scores['macro_f1']:.4f} -> {out}")


if __name__ == "__main__":
    main()
