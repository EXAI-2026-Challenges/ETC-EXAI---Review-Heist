"""Score a blend dir's test predictions against labelled fresh reviews (scraped after the
training snapshot, never seen in training). Usage: python -m model.eval_fresh <blend_dir> <labels.parquet>"""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from model.artifacts import PCOLS
from model.cv import macro_f1, per_class_f1
from model.data import CLASSES

blend, labels = sys.argv[1], sys.argv[2]
p = pd.read_parquet(f"{blend}/test_probs.parquet")
y = pd.read_parquet(labels).rename(columns={"review_id": "id"})
y["label"] = y["sentiment"].str.lower()
m = y.merge(p, on="id", validate="1:1")
assert len(m) == len(y), "missing predictions"
pred = np.array(CLASSES)[m[PCOLS].to_numpy().argmax(1)]
print(f"fresh reviews: {len(m)}  macro-F1 {macro_f1(m['label'], pred):.4f}  "
      f"accuracy {(pred == m['label']).mean():.4f}")
print("per-class", {k: round(v, 3) for k, v in per_class_f1(m["label"], pred).items()})
print("confusion (rows=true, cols=pred)", CLASSES)
print(confusion_matrix(m["label"], pred, labels=CLASSES))
