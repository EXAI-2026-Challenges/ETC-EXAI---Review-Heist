"""Full-harvest run on a local NVIDIA PC (~1 h): proven models retrained on all 4,449 reviews.

Members: XLM-R large (lr 1e-5, batch 16, 6 ep) and mmBERT-base (lr 3e-5, batch 32, 4 ep), new
seeds, 5 folds each on the folds of model.extend_folds (the 4,094 old rows keep their fold), plus
word and char TF-IDF on CPU. A model is started only if its 5 folds are projected to finish before
--hard-min (a partial 5-fold is useless). The new members are blended with the 8 current ones on
the 4,094 OOF rows they all share, so the score compares directly with the current best 0.8122.
Nothing is submitted: the decision is in out/full4449/SUMMARY.md.

Setup:  unzip -o submissions/out/full_bundle.zip   (repo root)
Run:    python -m gpu.run_full                     (all visible GPUs; CUDA_VISIBLE_DEVICES to pick)
Smoke:  python -m gpu.run_full --smoke             (CPU, tiny model, ~440 rows, minutes)
Output: out/full4449/ (SUMMARY.md, submission.csv, artifacts without weights, runs) + out/full4449.zip
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from model.artifacts import PCOLS, folds_path, load_artifact
from model.cv import macro_f1, per_class_f1, save_folds
from model.data import CLASSES, load_harvest
from model.extend_folds import extend_folds
from model.tune import apply_bias, common_rows
from runlog import file_sha256

PY = sys.executable
T0 = time.time()
TINY = "hf-internal-testing/tiny-random-XLMRobertaForSequenceClassification"
# name: (model id, args, fold time relative to XLM-R large); in priority order
MODELS = {
    "f_xlmrl_s101": ("FacebookAI/xlm-roberta-large", ["--lr", "1e-5", "--batch", "16", "--seeds", "101"], 1.0),
    "f_mmbert_s101": ("jhu-clsp/mmBERT-base", ["--lr", "3e-5", "--batch", "32", "--epochs", "4",
                                               "--seeds", "101"], 0.35),
    "f_xlmrl_s202": ("FacebookAI/xlm-roberta-large", ["--lr", "1e-5", "--batch", "16", "--seeds", "202"], 1.0),
    "f_mmbert_s202": ("jhu-clsp/mmBERT-base", ["--lr", "3e-5", "--batch", "32", "--epochs", "4",
                                               "--seeds", "202"], 0.35),
}
FAMILY = {"f_xlmrl": "xlmrl", "f_mmbert": "mmbert", "f_tfidf": "tfidf", "f_char_tfidf": "chartfidf"}


def minutes() -> float:
    return (time.time() - T0) / 60


def artifact_of(log: str) -> str | None:
    m = re.findall(r"^artifacts: (.*)$", Path(log).read_text(), re.M)
    return m[-1] if m else None


def oof_of(d: str) -> pd.DataFrame:
    return load_artifact(d)[0].sort_values("id").reset_index(drop=True)


def blend_scores(dirs: list[str], rows=None) -> tuple[float, dict, pd.DataFrame]:
    """Equal-weight blend on the ids all members share (optionally only `rows`)."""
    o = common_rows([oof_of(d) for d in dirs])
    p = np.mean([x[PCOLS].to_numpy() for x in o], 0)
    keep = np.ones(len(p), bool) if rows is None else o[0]["id"].isin(rows).to_numpy()
    y, pred = o[0]["label"][keep], apply_bias(p[keep], [0, 0, 0])
    return macro_f1(y, pred), per_class_f1(y, pred), o[0][keep].assign(pred=pred)


def preflight(smoke: bool) -> tuple[list, list[str]]:
    if smoke:
        return [None], ["--precision", "fp32"]
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU visible to torch (install the CUDA build of torch)")
    gpus = list(range(torch.cuda.device_count()))
    vram = min(torch.cuda.get_device_properties(g).total_memory for g in gpus) / 2**30
    prec = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    print(f"torch {torch.__version__} | {len(gpus)}× {torch.cuda.get_device_name(0)} "
          f"| {vram:.0f} GB | {prec}")
    extra = ["--precision", prec]
    if vram < 16:
        print("VRAM < 16 GB: gradient checkpointing for XLM-R large")
        for n, (m, args, r) in MODELS.items():
            if "xlm-roberta-large" in m:
                MODELS[n] = (m, args + ["--grad-ckpt"], r)
    return gpus, extra


def make_smoke_data(full: dict) -> tuple[str, str]:
    """~440-row harvest (400 old rows + 40 new) with folds extended exactly like the real run."""
    d = Path("data/smoke"); d.mkdir(parents=True, exist_ok=True)
    oh, h = load_harvest(full["old_harvest"]), load_harvest(full["harvest"])
    old_ids = sorted(oh["id"])[:400]
    new_ids = sorted(set(h["id"]) - set(oh["id"]))[:40]
    raw = pd.read_parquet(full["harvest"])
    sm_old, sm = d / "harvest_old.parquet", d / "harvest.parquet"
    raw[raw["review_id"].isin(old_ids)].to_parquet(sm_old, index=False)
    raw[raw["review_id"].isin(old_ids + new_ids)].to_parquet(sm, index=False)
    old = pd.read_csv("data/folds/folds_91f52ceff78f_s42.csv", dtype={"id": str})
    folds = extend_folds(old[old["id"].isin(old_ids)], load_harvest(sm_old), load_harvest(sm))
    sha = file_sha256(sm)
    save_folds(folds, folds_path(sha, 42), {"harvest_sha256": sha, "seed": 42, "smoke": True})
    return str(sm), str(folds_path(sha, 42))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="CPU, tiny model, small data")
    ap.add_argument("--hard-min", type=float, default=58, help="all training stops here")
    ap.add_argument("--models", nargs="*", default=list(MODELS), help="subset of " + " ".join(MODELS))
    a = ap.parse_args()

    full = json.loads(Path("FULL.json").read_text())
    for f in [full["old_harvest"], full["harvest"], full["folds"], "data/kaggle/test.csv",
              *[d for ds in full["members"].values() for d in ds]]:
        if not Path(f).exists():
            raise SystemExit(f"missing {f}: unzip -o submissions/out/full_bundle.zip at the repo root")
    harvest, exp = full["harvest"], "full4449"
    if file_sha256(harvest)[:12] not in full["folds"]:
        raise SystemExit("extended folds do not match the harvest file")
    old_all = [d for ds in full["members"].values() for d in ds]
    base_f1, base_pc, _ = blend_scores(old_all)
    print(f"baseline (8 members, 4,094 rows) OOF {base_f1:.4f}")
    assert abs(base_f1 - full["oof_macro_f1"]) < 0.001, "baseline not reproduced: wrong bundle?"
    old_rows = set(oof_of(old_all[0])["id"])

    gpus, prec = preflight(a.smoke)
    models = {n: MODELS[n] for n in a.models}
    if a.smoke:
        harvest, _ = make_smoke_data(full)
        exp, a.hard_min = "smoke_full4449", min(a.hard_min, 15)
        models = {n: (TINY, ["--epochs", "1", "--batch", "16", "--seeds", "101"], 1.0)
                  for n in list(models)[:2]}
    out = Path("out") / exp
    shutil.rmtree(out, ignore_errors=True)
    (out / "artifacts").mkdir(parents=True); (out / "runs").mkdir()
    Path("runs").mkdir(exist_ok=True)

    rev = {}
    if models:
        from huggingface_hub import HfApi, snapshot_download
    for m, _, _ in models.values():
        if m not in rev:
            rev[m] = HfApi().model_info(m).sha
            files = HfApi().list_repo_files(m, revision=rev[m])
            weights = ["*.safetensors"] if any(f.endswith(".safetensors") for f in files) else ["*.bin"]
            snapshot_download(m, revision=rev[m], allow_patterns=["*.json", "*.model", "*.txt", *weights])
    print(f"models ready at {minutes():.1f} min", rev)

    def cpu_job(name, args):
        return subprocess.Popen([PY, "-m", "model.baseline", "--harvest", harvest, *args, "--name", name],
                                stdout=open(f"runs/{name}.log", "w"), stderr=subprocess.STDOUT)
    cpu = {"f_tfidf": cpu_job("f_tfidf", []),
           "f_char_tfidf": cpu_job("f_char_tfidf", ["--analyzer", "char", "--no-word", "--C", "10"])}

    def ft(gpu, name, k):
        m, args, _ = models[name]
        cmd = [PY, "-m", "model.finetune", "--allow-pretrained", "--harvest", harvest, "--holdout", "",
               "--name", f"{name}_k{k}", "--folds", str(k), "--model", m, "--revision", rev[m], *prec, *args]
        env = {**os.environ} if gpu is None else {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        return subprocess.Popen(cmd, stdout=open(f"runs/{name}_k{k}.log", "w"),
                                stderr=subprocess.STDOUT, env=env)

    fold_min: dict[str, float] = {}       # measured minutes per fold, by model id
    def est(name):  # projected minutes per fold, scaled from any model measured so far
        m, _, ratio = models[name]
        if m in fold_min:
            return fold_min[m]
        return next((fold_min[m2] / r2 * ratio for m2, _, r2 in models.values() if m2 in fold_min), None)

    pending = list(models)                 # models not started yet
    queue: list[tuple[str, int]] = []      # folds of started models
    running, done, failed, took, skipped = {}, {}, [], {}, []
    while pending or queue or running:
        if not queue and pending:          # start the next model only if it can finish
            n = pending.pop(0)
            e = est(n)
            left = max([e_ for e_ in [est(r[0]) for r in running.values()] if e_] or [0])
            proj = minutes() + left + (math.ceil(5 / len(gpus)) * e if e else 0)
            if e is not None and proj > a.hard_min:
                skipped.append(n); print(f"[skip] {n}: projected end {proj:.0f} min > {a.hard_min}")
                continue
            queue = [(n, k) for k in range(5)]
            print(f"{minutes():5.1f} min  start {n}" + (f" (projected end {proj:.0f} min)" if e else ""))
        for g in gpus:
            if g not in running and queue:
                n, k = queue.pop(0); running[g] = (n, k, ft(g, n, k), time.time())
        for g, (n, k, p, t) in list(running.items()):
            if p.poll() is None:
                continue
            del running[g]
            art = artifact_of(f"runs/{n}_k{k}.log")
            if p.returncode or not art:
                failed.append((n, k)); print(f"[failed] {n} fold {k}:\n" + Path(f"runs/{n}_k{k}.log").read_text()[-2000:])
                queue = [j for j in queue if j[0] != n]
                continue
            took[(n, k)] = (time.time() - t) / 60
            fold_min.setdefault(models[n][0], took[(n, k)])
            done[(n, k)] = art
            print(f"{minutes():5.1f} min  {n} fold {k} done in {took[(n, k)]:.1f} min")
        if minutes() > a.hard_min:
            pending, queue = [], []
            for g, (n, k, p, _) in list(running.items()):
                p.kill(); del running[g]; print(f"[hard deadline] stopped {n} fold {k}")
        time.sleep(2 if a.smoke else 10)

    def keep(d):
        dst = out / "artifacts" / Path(d).name; dst.mkdir(parents=True, exist_ok=True)
        for f in ["oof.parquet", "test_probs.parquet", "tune.json"]:
            if (Path(d) / f).exists():
                shutil.copy2(Path(d) / f, dst / f)

    new = {}
    for n in models:
        if all((n, k) in done for k in range(5)):
            with open(f"runs/{n}.log", "w") as log:
                subprocess.run([PY, "-m", "model.merge_folds", "--name", n, *[done[(n, k)] for k in range(5)]],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            new[n] = artifact_of(f"runs/{n}.log"); keep(new[n])
        elif n not in skipped:
            print(f"{n}: incomplete ({sum((n, k) in done for k in range(5))}/5 folds), left out")
    for n, p in cpu.items():
        p.wait()
        art = artifact_of(f"runs/{n}.log")
        if p.returncode == 0 and art:
            new[n] = art; keep(art)
        else:
            print(f"[{n} failed]\n" + Path(f"runs/{n}.log").read_text()[-1500:])
    print(f"training finished at {minutes():.1f} min; new members: {list(new)}")
    if not new:
        raise SystemExit("no new member finished")

    # blend: old + new families, searched on the shared (old) OOF rows
    fam = {f: list(ds) for f, ds in full["members"].items()}
    for n, d in new.items():
        fam[FAMILY[re.sub(r"_s\d+$", "", n)]].append(d)
    r = subprocess.run([PY, "-m", "model.blend_search", "--common-ids", *[f"--family={k}={','.join(v)}" for k, v in fam.items()],
                        "--grid", "0", "0.5", "1", "2", "--min-gain", "0.002", "--out", str(out / "blend_search.json")],
                       capture_output=True, text=True, check=True)
    print(r.stdout)
    bs = json.loads((out / "blend_search.json").read_text())
    cmd = [PY, "-m", "model.tune", "--common-ids", *bs["members"]] + \
          (["--weights", *map(str, bs["weights"])] if bs["mode"] == "weighted" else [])
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    blend_dir = re.findall(r"^blend dir: (.*)$", r.stdout, re.M)[-1]
    spec = json.loads(Path(blend_dir, "tune.json").read_text())
    p = subprocess.run([PY, "-m", "model.predict", blend_dir, "--name", exp], capture_output=True, text=True)
    print(p.stdout, p.stderr[-1500:])
    valid = p.returncode == 0 and p.stdout.startswith("OK")
    keep(blend_dir)
    if valid:
        shutil.copy2(f"submissions/out/{exp}.csv", out / "submission.csv")

    # summary
    o = oof_of(blend_dir)
    pred = apply_bias(o[PCOLS].to_numpy(), spec.get("bias", [0, 0, 0]))
    pc = per_class_f1(o["label"], pred)
    base_f1, base_pc, _ = blend_scores(old_all, rows=set(o["id"]))   # same rows as the chosen blend
    fmt = lambda d: " / ".join(f"{d[c]:.3f}" for c in CLASSES)
    new_rows_ids = set(load_harvest(harvest)["id"]) - old_rows
    member_rows = []
    for n, d in new.items():
        x = oof_of(d)
        old_m, new_m = x[x["id"].isin(old_rows)], x[x["id"].isin(new_rows_ids)]
        a_old = apply_bias(old_m[PCOLS].to_numpy(), [0, 0, 0])
        a_new = apply_bias(new_m[PCOLS].to_numpy(), [0, 0, 0])
        t = sum(v for (m_, _), v in took.items() if m_ == n)
        member_rows.append(f"| {n} | {macro_f1(old_m['label'], a_old):.4f} | {fmt(per_class_f1(old_m['label'], a_old))} "
                           f"| {macro_f1(new_m['label'], a_new) if len(new_m) else float('nan'):.4f} | {t:.1f} |")
    blends = [("old 8 members (current best)", old_all), ("old + new, equal", [d for ds in fam.values() for d in ds]),
              ("new members only", list(new.values()))]
    blend_rows = []
    for name, dirs in blends:
        s, c, _ = blend_scores(dirs, rows=set(o["id"]))
        blend_rows.append(f"| {name} | {len(dirs)} | {s:.4f} | {fmt(c)} |")
    if len(new) > 1:   # the only honest check on rows no old member ever saw
        s_new, c_new, _ = blend_scores(list(new.values()), rows=new_rows_ids)
        blend_rows.append(f"| new members only, on the {len(new_rows_ids)} new rows | {len(new)} | {s_new:.4f} | {fmt(c_new)} |")

    txt = load_harvest(harvest)[["id", "text"]]
    seg = o.assign(new_pred=pred).merge(txt, on="id", how="left")
    AR, LA = re.compile(r"[؀-ۿ]"), re.compile(r"[A-Za-z]")
    AZ = re.compile(r"\b(?=\w*[A-Za-z])(?=\w*[2379])[A-Za-z0-9]+\b")
    MIX = re.compile(r"\b(mais|but|par contre|sauf|however|bsah|bessah)\b|لكن", re.I)
    def segment(t):
        ar, la = bool(AR.search(t)), bool(LA.search(t))
        return "Arabic + Latin" if ar and la else "Arabic script" if ar else "Arabizi" if AZ.search(t) else "Latin (FR/EN)"
    seg["segment"], seg["mixed"] = seg["text"].map(segment), seg["text"].map(lambda t: bool(MIX.search(t)))
    _, _, old_b = blend_scores(old_all)
    seg = seg.merge(old_b[["id", "pred"]].rename(columns={"pred": "old_pred"}), on="id")
    seg_rows = []
    for name, m in [*[(s, seg["segment"] == s) for s in sorted(seg["segment"].unique())],
                    ("mixed wording", seg["mixed"]), ("all", seg["id"].notna())]:
        g = seg[m]
        seg_rows.append(f"| {name} | {len(g)} | {macro_f1(g['label'], g['old_pred']):.4f} | "
                        f"{macro_f1(g['label'], g['new_pred']):.4f} | "
                        f"{per_class_f1(g['label'], g['old_pred'])['neutral']:.3f} → "
                        f"{per_class_f1(g['label'], g['new_pred'])['neutral']:.3f} |")

    changed = None
    if valid and Path(full["fallback_csv"]).exists():
        mm = pd.read_csv(f"submissions/out/{exp}.csv").merge(pd.read_csv(full["fallback_csv"]), on="id")
        changed = int((mm["sentiment_x"] != mm["sentiment_y"]).sum())
    gain = spec["untuned"] - base_f1
    checks = {"OOF gain >= 0.002": gain >= 0.002, "neutral F1 not lower": pc["neutral"] >= base_pc["neutral"] - 1e-9,
              "validator OK": valid}
    decision = f"SUBMIT {exp}.csv" if all(checks.values()) else "KEEP the current submission"
    gpu_name = "CPU (smoke)" if a.smoke else __import__("torch").cuda.get_device_name(0)
    md = f"""# Full-harvest run ({len(load_harvest(harvest))} reviews, {minutes():.0f} min on {len(gpus)}× {gpu_name})

**Decision: {decision}**. Checks: {', '.join(f"{k}: {'yes' if v else 'NO'}" for k, v in checks.items())}

**Chosen blend OOF macro-F1 {spec['untuned']:.4f}** (nested_tuned {spec['nested_tuned']:.4f}) on the {spec.get('oof_rows')} rows every member shares, vs current best {base_f1:.4f} ({gain:+.4f}).
Per-class F1 neg / neu / pos: {fmt(pc)} (before {fmt(base_pc)}). Bias {spec['bias']}.
Blend search: {bs['mode']} (equal {bs['equal']:.4f}, nested-weighted {bs['nested_weighted']:.4f}, family weights {bs['family_weights']}).
Submission: `submission.csv` ({p.stdout.strip() or 'FAILED'}); test predictions changed vs `{full['fallback_csv']}`: {changed}.

| new member | OOF on old rows | F1 neg / neu / pos | OOF on new rows | GPU min |
|---|---|---|---|---|
{chr(10).join(member_rows)}

| blend (equal weights) | members | OOF macro-F1 | F1 neg / neu / pos |
|---|---|---|---|
{chr(10).join(blend_rows)}

| segment | rows | macro-F1 before | after | neutral F1 |
|---|---|---|---|---|
{chr(10).join(seg_rows)}

Members (weights): {', '.join(f'`{Path(m).name}` ({w})' for m, w in zip(bs['members'], bs['weights']))}
Revisions: {json.dumps(rev)}. Skipped (would not finish): {skipped or 'none'}. Failed folds: {failed or 'none'}.
Blend dir: `{Path(blend_dir).name}`.
"""
    (out / "SUMMARY.md").write_text(md)
    for f in Path("runs").glob("*"):
        if f.is_file() and (re.search(r"f_(xlmrl|mmbert|tfidf|char_tfidf)", f.name) or
                            (f.stat().st_mtime >= T0 and f.suffix == ".json")):
            shutil.copy2(f, out / "runs")
    print(shutil.make_archive(str(out), "zip", out))
    print(md)


if __name__ == "__main__":
    main()
