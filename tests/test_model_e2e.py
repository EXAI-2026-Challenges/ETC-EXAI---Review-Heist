"""End to end on synthetic data: harvest -> baseline -> tune -> predict -> validator."""

import json
import sys

import numpy as np
import pandas as pd
import pytest

from model import baseline, blend_search, predict, pseudo_label, tune
from model.data import load_harvest, map_labels, script_mix

POS = ["mli7", "bnin", "excellent", "top", "زوين", "3jbni"]
NEG = ["khayeb", "nul", "dégoutant", "خايب", "ma3jbnich", "mauvais"]
NEU = ["normal", "moyen", "3adi", "عادي", "ça va", "average"]
FILL = ["restaurant", "couscous", "service", "lmakla", "prix", "المطعم"]


def synth(n, rng, labeled=True):
    rows = []
    for i in range(n):
        lab = ["positive", "negative", "neutral"][rng.choice(3, p=[0.5, 0.35, 0.15])]
        vocab = {"positive": POS, "negative": NEG, "neutral": NEU}[lab]
        text = " ".join(list(rng.choice(FILL, 3)) + list(rng.choice(vocab, 2)))
        rows.append({"review_id": f"h{i}", "text": text, "sentiment": lab} if labeled
                    else {"id": f"t{i:04d}", "review": text})
    return pd.DataFrame(rows)


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    (tmp_path / "data/harvest").mkdir(parents=True)
    (tmp_path / "data/kaggle").mkdir(parents=True)
    synth(400, rng).to_parquet(tmp_path / "data/harvest/harvest.parquet", index=False)
    synth(60, rng, labeled=False).to_csv(tmp_path / "data/kaggle/test.csv", index=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HEIST_RUNS_DIR", str(tmp_path / "runs"))
    return tmp_path


def cli(monkeypatch, mod, *args):
    monkeypatch.setattr(sys, "argv", [mod.__name__, *args])
    mod.main()


def test_pipeline(workdir, monkeypatch):
    cli(monkeypatch, baseline)
    runs = sorted((workdir / "runs").glob("*baseline*.json"))
    rec = json.loads(runs[-1].read_text())
    assert rec["status"] == "ok" and rec["results"]["cv"]["macro_f1"] > 0.9
    art = rec["results"]["artifacts"]

    cli(monkeypatch, tune, art)
    blend_dir = sorted((workdir / "data/artifacts").glob("blend_*"))[-1]
    assert json.loads((blend_dir / "tune.json").read_text())["untuned"] > 0.9

    cli(monkeypatch, predict, str(blend_dir), "--name", "t")
    sub = pd.read_csv(workdir / "submissions/out/t.csv", dtype=str)
    test = pd.read_csv(workdir / "data/kaggle/test.csv", dtype=str)
    assert sub["id"].tolist() == test["id"].tolist()

    cli(monkeypatch, pseudo_label, str(blend_dir), "--min-prob", "0.6")
    pl = load_harvest("data/pseudo/pseudo_labels.parquet")  # read as --extra-train
    probs = pd.read_parquet(blend_dir / "test_probs.parquet")
    assert 0 < len(pl) == (probs.filter(like="p_").max(axis=1) >= 0.6).sum()
    assert pl["id"].str.startswith("pl_").all() and not set(pl["id"]) & set(load_harvest(
        "data/harvest/harvest.parquet")["id"])


def test_folds_reused_across_models(workdir, monkeypatch):
    cli(monkeypatch, baseline)
    cli(monkeypatch, baseline, "--C", "1.0", "--name", "b2")
    assert len(list((workdir / "data/folds").glob("*.csv"))) == 1
    arts = sorted(str(p) for p in (workdir / "data/artifacts").iterdir())
    cli(monkeypatch, tune, *arts)  # blending two models on the same folds works


def test_char_only_baseline_and_blend_search(workdir, monkeypatch):
    cli(monkeypatch, baseline, "--name", "wb")
    cli(monkeypatch, baseline, "--analyzer", "char", "--no-word", "--C", "10", "--name", "ch")
    rec = json.loads(sorted((workdir / "runs").glob("*_ch.json"))[-1].read_text())
    assert rec["params"]["analyzer"] == "char" and rec["params"]["model"] == "tfidf_char_lr"
    wb, ch = (str(next((workdir / "data/artifacts").glob(f"*_{n}"))) for n in ("wb", "ch"))

    cli(monkeypatch, blend_search, "--family", f"wb={wb}", "--family", f"ch={ch}",
        "--min-gain", "1.0", "--out", "bs.json")  # unreachable gain -> equal weights
    res = json.loads((workdir / "bs.json").read_text())
    assert res["mode"] == "equal" and res["members"] == [wb, ch] and res["weights"] == [1.0, 1.0]
    assert res["nested_weighted"] <= res["in_sample_weighted"] + 1e-12

    cli(monkeypatch, blend_search, "--family", f"wb={wb}", "--family", f"ch={ch}",
        "--min-gain", "-1.0", "--out", "bs.json")  # forced weighted: zero-weight members dropped
    res = json.loads((workdir / "bs.json").read_text())
    assert res["mode"] == "weighted" and len(res["members"]) == len(res["weights"]) >= 1
    cli(monkeypatch, tune, *res["members"], "--weights", *map(str, res["weights"]))


def test_map_labels_rejects_unknown():
    assert map_labels(["Positive", " NEUTRE", "neg"]) == ["positive", "neutral", "negative"]
    with pytest.raises(ValueError, match="unmapped"):
        map_labels(["positive", "5 stars"])


def test_script_mix():
    m = script_mix(["مليح بزاف", "c'est top", "mli7 bzaf", "top مليح"])
    assert m["arabic_script"] == 0.5 and m["latin"] == 0.75 and m["both"] == 0.25
    assert m["arabizi_digits"] == 0.25


def test_fast_f1_matches_sklearn():
    from model.cv import macro_f1
    from model.data import CLASSES
    from model.tune import _fast_macro_f1

    rng = np.random.default_rng(1)
    y, p = rng.integers(0, 3, 500), rng.integers(0, 3, 500)
    p[p == 1] = 0  # a class never predicted
    c = np.array(CLASSES)
    assert abs(_fast_macro_f1(y, p) - macro_f1(c[y], c[p])) < 1e-12


def test_common_ids_blend(workdir, monkeypatch):
    """Members with different OOF row sets (extended folds) blend on their shared ids."""
    cli(monkeypatch, baseline, "--name", "a")
    a = next((workdir / "data/artifacts").glob("*_a"))
    b = workdir / "data/artifacts/b"
    b.mkdir()
    oof = pd.read_parquet(a / "oof.parquet")
    extra = oof.head(5).assign(id=[f"new{i}" for i in range(5)])
    pd.concat([oof, extra]).to_parquet(b / "oof.parquet", index=False)
    (b / "test_probs.parquet").write_bytes((a / "test_probs.parquet").read_bytes())

    with pytest.raises(ValueError, match="ids"):
        cli(monkeypatch, tune, str(a), str(b))
    cli(monkeypatch, blend_search, "--common-ids", "--family", f"a={a}", "--family", f"b={b}",
        "--out", "bs.json")
    assert json.loads((workdir / "bs.json").read_text())["oof_rows"] == len(oof)
    cli(monkeypatch, tune, "--common-ids", str(a), str(b))
    blend_dir = sorted((workdir / "data/artifacts").glob("blend_*"))[-1]
    spec = json.loads((blend_dir / "tune.json").read_text())
    assert spec["oof_rows"] == len(oof) == len(pd.read_parquet(blend_dir / "oof.parquet"))
