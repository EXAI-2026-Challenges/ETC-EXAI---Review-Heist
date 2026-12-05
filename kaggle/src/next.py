"""Source of kaggle/next.ipynb (build: python kaggle/build_notebooks.py)."""

# %% [markdown]
# # Review Heist: next run — cleaned labels + new reviews (~50 min on 2× T4)
#
# Every new model is trained on its fold's training rows **minus 126 likely-mislabelled rows**
# (`data/clean/flags.csv`) **plus 295 reviews scraped after the snapshot**
# (`data/extra/new_reviews.parquet`). Validation rows are never touched, so the out-of-fold score
# is on the original 4,094 labels and compares directly with the current best, 0.8122.
#
# New members: XLM-R large seed 21 (6 ep), mmBERT seed 21 (4 ep) on the GPUs, TF-IDF + char
# TF-IDF on CPU. They are blended with the 8 current members. Results go to
# `gdrive:review-heist/kaggle/next/`. Nothing is submitted automatically.
#
# Settings: GPU T4 ×2, Internet on, dataset `review-heist-bundle` (**latest version**),
# Secret `RCLONE_CONF`. Use **Save & Run All (commit)**.
#
# Time guard: at `SOFT_MIN` unfinished mmBERT jobs are dropped; at `HARD_MIN` all training stops
# and the blend uses whatever finished. The 8 current members are always there.


# %%
import glob, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

T0 = time.time()
SOFT_MIN, HARD_MIN = 50, 62
def minutes(): return (time.time() - T0) / 60

src = Path(next(iter(glob.glob("/kaggle/input/**/BEST_BLEND.json", recursive=True)))).parent
# code-version check FIRST: an older dataset version has no --drop-ids / flags (last run's failure)
missing = [m for m, ok in [
    ("model/finetune.py --drop-ids", "--drop-ids" in (src / "model/finetune.py").read_text()),
    ("model/baseline.py --drop-ids", "--drop-ids" in (src / "model/baseline.py").read_text()),
    ("model/clean_labels.py", (src / "model/clean_labels.py").exists()),
    ("data/clean/flags.csv", (src / "data/clean/flags.csv").exists()),
    ("data/extra/new_reviews.parquet", (src / "data/extra/new_reviews.parquet").exists()),
    ("NEXT.json", (src / "NEXT.json").exists())] if not ok]
if missing:
    raise SystemExit(f"Attach the LATEST version of the review-heist-bundle dataset. Missing: {missing}")

RH, OUT = Path("/kaggle/working/rh"), Path("/kaggle/working/out")
shutil.copytree(src, RH, dirs_exist_ok=True)   # always refresh code from the bundle
os.chdir(RH); sys.path.insert(0, str(RH))
(RH / "runs").mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
subprocess.run('pip install -q "transformers>=5" peft accelerate sentencepiece protobuf pyarrow',
               shell=True, check=True)
PY = sys.executable
HARVEST = "data/harvest_full/harvest.parquet"
FLAGS, EXTRA = "data/clean/flags.csv", "data/extra/new_reviews.parquet"
CLEAN = ["--drop-ids", FLAGS, "--extra-train", EXTRA]
NEXT = json.loads(Path("NEXT.json").read_text())
GPUS = list(range(int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True,
                                     text=True).stdout.strip() or 0)))
print("bundle", src, "| GPUs", GPUS, f"| {minutes():.1f} min")
assert GPUS, "no GPU: set Accelerator = GPU T4 x2"


# %% [markdown]
# ## rclone → Google Drive (checked before any training; the secret is never printed)


# %%
import base64, binascii
from kaggle_secrets import UserSecretsClient
conf = Path("/root/.config/rclone/rclone.conf"); conf.parent.mkdir(parents=True, exist_ok=True)
raw = (UserSecretsClient().get_secret("RCLONE_CONF") or "").strip()
if not raw.startswith("["):     # pasted as one line: base64 -w0 ~/.config/rclone/rclone.conf
    try:
        raw = base64.b64decode(raw, validate=True).decode()
    except (binascii.Error, UnicodeDecodeError):
        raise SystemExit("RCLONE_CONF is neither an rclone.conf nor base64 of one") from None
conf.write_text(raw if raw.endswith("\n") else raw + "\n"); conf.chmod(0o600)
del raw
subprocess.run("which rclone || (curl -s https://rclone.org/install.sh | bash)", shell=True,
               check=True, stdout=subprocess.DEVNULL)
REMOTE, EXP = "gdrive:review-heist/kaggle", "next"
remotes = subprocess.run(["rclone", "listremotes"], capture_output=True, text=True).stdout.split()
assert "gdrive:" in remotes, f"RCLONE_CONF has remotes {remotes}, need a [gdrive] section"
probe = OUT / "_probe.txt"; probe.write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
r = subprocess.run(["rclone", "copyto", str(probe), f"{REMOTE}/{EXP}/_probe.txt"], capture_output=True, text=True)
assert r.returncode == 0, "Drive write failed (token expired? client_id retired?):\n" + r.stderr[-1500:]
print("Drive OK:", f"{REMOTE}/{EXP}")
D = OUT / EXP; (D / "artifacts").mkdir(parents=True, exist_ok=True); (D / "runs").mkdir(exist_ok=True)

def upload():
    for f in glob.glob("runs/n_*") + glob.glob("runs/*_n_*.json") + glob.glob("runs/*blend_search.json") + \
             glob.glob("runs/*tune_blend.json") + glob.glob("runs/*predict_kaggle_next.json"):
        shutil.copy2(f, D / "runs")
    subprocess.run(["rclone", "copy", str(D), f"{REMOTE}/{EXP}", "--exclude", "*.safetensors",
                    "--exclude", "*.bin"], check=True)

def keep(d):  # artifact dir -> out/next/artifacts (probabilities only, no weights)
    dst = D / "artifacts" / Path(d).name; dst.mkdir(parents=True, exist_ok=True)
    for f in ["oof.parquet", "test_probs.parquet", "tune.json"]:
        if (Path(d) / f).exists():
            shutil.copy2(Path(d) / f, dst / f)


# %% [markdown]
# ## Baseline check: the 8 current members (equal blend) must give OOF 0.8122


# %%
import numpy as np
import pandas as pd
from model.artifacts import PCOLS, load_artifact
from model.cv import macro_f1, per_class_f1
from model.data import CLASSES
from model.tune import apply_bias

OLD = NEXT["members"]           # family -> list of the 8 current member dirs
OLD_ALL = [d for ds in OLD.values() for d in ds]
def oof_of(d): return load_artifact(d)[0].sort_values("id").reset_index(drop=True)
def scores(dirs):
    o = [oof_of(d) for d in dirs]
    pred = apply_bias(np.mean([x[PCOLS].to_numpy() for x in o], 0), [0, 0, 0])
    return macro_f1(o[0]["label"], pred), per_class_f1(o[0]["label"], pred)
base_f1, base_pc = scores(OLD_ALL)
print(f"baseline OOF {base_f1:.4f}", {k: round(v, 3) for k, v in base_pc.items()})
assert abs(base_f1 - NEXT["oof_macro_f1"]) < 0.001, "baseline not reproduced: wrong bundle / folds?"
print("flags:", len(pd.read_csv(FLAGS)), "| extra rows:", len(pd.read_parquet(EXTRA)),
      "| measured flag leak (TF-IDF):", NEXT.get("flag_leak"))


# %% [markdown]
# ## Train (1 fold per GPU, longest jobs first) + both TF-IDF models on CPU


# %%
from huggingface_hub import HfApi, snapshot_download
MODELS = {  # name: (model id, args); longest first
    "n_xlmrl_s21": ("FacebookAI/xlm-roberta-large", ["--lr", "1e-5", "--batch", "16", "--seeds", "21"]),
    "n_mmbert_s21": ("jhu-clsp/mmBERT-base", ["--lr", "3e-5", "--batch", "32", "--epochs", "4",
                                              "--seeds", "21"]),
}
REV = {}
for n, (m, _) in MODELS.items():
    REV[n] = HfApi().model_info(m).sha
    snapshot_download(m, revision=REV[n], allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"])
print(f"models ready at {minutes():.1f} min", REV)

def cpu_job(name, extra_args):
    return subprocess.Popen([PY, "-m", "model.baseline", "--harvest", HARVEST, *CLEAN, *extra_args,
                             "--name", name], stdout=open(f"runs/{name}.log", "w"), stderr=subprocess.STDOUT)
cpu = {"n_tfidf": cpu_job("n_tfidf", []),
       "n_char_tfidf": cpu_job("n_char_tfidf", ["--analyzer", "char", "--no-word", "--C", "10"])}

def ft(gpu, name, k):
    m, args = MODELS[name]
    cmd = [PY, "-m", "model.finetune", "--allow-pretrained", "--harvest", HARVEST, "--holdout", "",
           *CLEAN, "--name", f"{name}_k{k}", "--folds", str(k), "--model", m, "--revision", REV[name], *args]
    return subprocess.Popen(cmd, stdout=open(f"runs/{name}_k{k}.log", "w"), stderr=subprocess.STDOUT,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})

queue = [(n, k) for n in MODELS for k in range(5)]
running, done, failed, took = {}, {}, [], {}
while queue or running:
    for g in GPUS:
        if g not in running and queue:
            n, k = queue.pop(0); running[g] = (n, k, ft(g, n, k), time.time())
    for g, (n, k, p, t) in list(running.items()):
        if p.poll() is None:
            continue
        del running[g]
        if p.returncode:
            failed.append((n, k)); print(f"[failed] {n} fold {k}:\n" + Path(f"runs/{n}_k{k}.log").read_text()[-1500:])
            continue
        took[(n, k)] = (time.time() - t) / 60
        done[(n, k)] = re.findall(r"^artifacts: (.*)$", Path(f"runs/{n}_k{k}.log").read_text(), re.M)[-1]
        print(f"{minutes():5.1f} min  {n} fold {k} done in {took[(n, k)]:.1f} min")
        if n == "n_xlmrl_s21" and len([1 for (a, _) in took if a == n]) == 1:
            print(f"   projected end of XLM-R large: ~{minutes() + 2 * took[(n, k)]:.0f} min "
                  f"(soft {SOFT_MIN}, hard {HARD_MIN})")
    if minutes() > SOFT_MIN:
        queue = [j for j in queue if j[0] != "n_mmbert_s21"]
        for g, (n, k, p, _) in list(running.items()):
            if n == "n_mmbert_s21":
                p.kill(); del running[g]; print(f"[soft deadline] dropped {n} fold {k}")
    if minutes() > HARD_MIN:
        queue = []
        for g, (n, k, p, _) in list(running.items()):
            p.kill(); del running[g]; print(f"[hard deadline] stopped {n} fold {k}")
    time.sleep(10)

NEW = {}
for n in MODELS:
    if all((n, k) in done for k in range(5)):
        with open(f"runs/{n}.log", "w") as log:
            subprocess.run([PY, "-m", "model.merge_folds", "--name", n, *[done[(n, k)] for k in range(5)]],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        NEW[n] = re.findall(r"^artifacts: (.*)$", Path(f"runs/{n}.log").read_text(), re.M)[-1]
        keep(NEW[n])
    else:
        print(f"{n}: incomplete ({sum((n, k) in done for k in range(5))}/5 folds), left out of the blend")
for n, p in cpu.items():
    p.wait()
    m = re.findall(r"^artifacts: (.*)$", Path(f"runs/{n}.log").read_text(), re.M)
    if p.returncode == 0 and m:
        NEW[n] = m[-1]; keep(NEW[n])
    else:
        print(f"[{n} failed, blending without it]\n" + Path(f"runs/{n}.log").read_text()[-1500:])
upload()
print(f"training finished at {minutes():.1f} min; new members:", list(NEW))


# %% [markdown]
# ## Blend: equal weights unless family weights win by > 0.002 OOF under the nested check


# %%
FAM_NEW = {"tfidf": "n_tfidf", "chartfidf": "n_char_tfidf", "mmbert": "n_mmbert_s21", "xlmrl": "n_xlmrl_s21"}
fam = {f: list(ds) + ([NEW[FAM_NEW[f]]] if FAM_NEW.get(f) in NEW else []) for f, ds in OLD.items()}
r = subprocess.run([PY, "-m", "model.blend_search", *[f"--family={k}={','.join(v)}" for k, v in fam.items()],
                    "--grid", "0", "0.5", "1", "2", "--min-gain", "0.002", "--out", str(D / "blend_search.json")],
                   capture_output=True, text=True, check=True)
print(r.stdout)
bs = json.loads((D / "blend_search.json").read_text())
cmd = [PY, "-m", "model.tune", *bs["members"]] + (["--weights", *map(str, bs["weights"])] if bs["mode"] == "weighted" else [])
r = subprocess.run(cmd, capture_output=True, text=True, check=True)
blend_dir = re.findall(r"^blend dir: (.*)$", r.stdout, re.M)[-1]
spec = json.loads(Path(blend_dir, "tune.json").read_text())
p = subprocess.run([PY, "-m", "model.predict", blend_dir, "--name", "kaggle_next"], capture_output=True, text=True)
print(p.stdout, p.stderr[-1500:])
valid = p.returncode == 0 and p.stdout.startswith("OK")
keep(blend_dir)
if valid:
    shutil.copy2("submissions/out/kaggle_next.csv", D / "submission.csv")


# %% [markdown]
# ## Summary + decision rule (submit the new CSV only if every check passes)


# %%
o = load_artifact(blend_dir)[0].sort_values("id").reset_index(drop=True)
pred = apply_bias(o[PCOLS].to_numpy(), spec.get("bias", [0, 0, 0]))
pc = per_class_f1(o["label"], pred)
fmt = lambda d: " / ".join(f"{d[c]:.3f}" for c in CLASSES)

# per-segment table (same segments as the error analysis)
txt = pd.read_parquet(HARVEST).rename(columns={"review_id": "id"})[["id", "text"]]
seg = o.merge(txt, on="id", how="left")
AR, LA = re.compile(r"[؀-ۿ]"), re.compile(r"[A-Za-z]")
AZ = re.compile(r"\b(?=\w*[A-Za-z])(?=\w*[2379])[A-Za-z0-9]+\b")
MIX = re.compile(r"\b(mais|but|par contre|sauf|however|bsah|bessah)\b|لكن", re.I)
def segment(t):
    a, l = bool(AR.search(t)), bool(LA.search(t))
    if a and l: return "Arabic + Latin"
    if a: return "Arabic script"
    if AZ.search(t): return "Arabizi"
    return "Latin (FR/EN)"
seg["segment"], seg["mixed"] = seg["text"].map(segment), seg["text"].map(lambda t: bool(MIX.search(t)))
old_o = [oof_of(d) for d in OLD_ALL]
seg["old_pred"] = np.array(CLASSES)[np.mean([x[PCOLS].to_numpy() for x in old_o], 0).argmax(1)]
seg["new_pred"] = pred
rows = []
for name, m in [*[(s, seg["segment"] == s) for s in sorted(seg["segment"].unique())],
                ("mixed wording", seg["mixed"]), ("all", seg["id"].notna())]:
    g = seg[m]
    rows.append(f"| {name} | {len(g)} | {macro_f1(g['label'], g['old_pred']):.4f} | "
                f"{macro_f1(g['label'], g['new_pred']):.4f} | "
                f"{per_class_f1(g['label'], g['old_pred'])['neutral']:.3f} → "
                f"{per_class_f1(g['label'], g['new_pred'])['neutral']:.3f} |")

new_rows = []
for n, d in NEW.items():
    s, c = scores([d])
    t = sum(v for (a, _), v in took.items() if a == n)
    new_rows.append(f"| {n} | `{Path(d).name}` | {s:.4f} | {fmt(c)} | {t:.1f} |")

changed = None
if valid:
    a_ = pd.read_csv("submissions/out/kaggle_next.csv"); b_ = pd.read_csv(NEXT["fallback_csv"])
    mm = a_.merge(b_, on="id"); changed = int((mm["sentiment_x"] != mm["sentiment_y"]).sum())

leak = float(NEXT.get("flag_leak") or 0.0)
gain = spec["untuned"] - base_f1
checks = {"OOF gain > leak + 0.002": gain > leak + 0.002,
          "neutral F1 not lower": pc["neutral"] >= base_pc["neutral"] - 1e-9,
          "validator OK": valid}
decision = "SUBMIT kaggle_next (submission.csv)" if all(checks.values()) else "KEEP kaggle_quick.csv"

md = f"""# next run: cleaned labels + new reviews ({minutes():.0f} min)

**Decision: {decision}**  — checks: {', '.join(f"{k}: {'yes' if v else 'NO'}" for k, v in checks.items())}

**Blend OOF macro-F1 {spec['untuned']:.4f}** (nested_tuned {spec['nested_tuned']:.4f}) vs current best {base_f1:.4f} ({gain:+.4f}).
Leak-adjusted gain (minus measured flag leak {leak:+.4f}): {gain - leak:+.4f}.
Per-class F1 neg / neu / pos: {fmt(pc)} (before {fmt(base_pc)}). Bias {spec['bias']}.
Blend search: {bs['mode']} (equal {bs['equal']:.4f}, nested-weighted {bs['nested_weighted']:.4f}, family weights {bs['family_weights']}).
Submission: `submission.csv` ({p.stdout.strip() or 'FAILED'}); test predictions changed vs kaggle_quick.csv: {changed}.
Training changes: dropped {len(pd.read_csv(FLAGS))} flagged rows from training folds, added {len(pd.read_parquet(EXTRA))} new reviews.

| new model | artifact | OOF macro-F1 | F1 neg / neu / pos | GPU min |
|---|---|---|---|---|
{chr(10).join(new_rows)}

| segment | rows | macro-F1 before | after | neutral F1 |
|---|---|---|---|---|
{chr(10).join(rows)}

Members (weights): {', '.join(f'`{Path(m).name}` ({w})' for m, w in zip(bs['members'], bs['weights']))}
Revisions: {json.dumps(REV)}. Failed folds: {failed or 'none'}. Blend dir: `{Path(blend_dir).name}`.
"""
(D / "SUMMARY.md").write_text(md)
upload()
print(md)
