"""Source of kaggle/quick.ipynb (build: python kaggle/build_notebooks.py)."""

# %% [markdown]
# # Review Heist: quick run (< 1 h on 2× T4)
#
# One more XLM-R large seed and one more mmBERT seed, a CPU-only char TF-IDF model, then a blend
# checked out-of-fold. Results go to `gdrive:review-heist/kaggle/quick/`. Nothing is submitted to Kaggle.
#
# Settings: GPU T4 ×2, Internet on, dataset `review-heist-bundle`, Secret `RCLONE_CONF`.
# Use **Save & Run All (commit)**.
#
# Time guard: at `SOFT_MIN` unfinished mmBERT jobs are dropped. At `HARD_MIN` all training stops
# and the blend uses only the finished models. The provided 5 members plus char TF-IDF are always there.


# %%
import glob, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

T0 = time.time()
SOFT_MIN, HARD_MIN = 55, 68          # minutes after start; the blend + upload adds ~3 min
def minutes(): return (time.time() - T0) / 60

src = Path(next(iter(glob.glob("/kaggle/input/**/BEST_BLEND.json", recursive=True)))).parent
RH, OUT = Path("/kaggle/working/rh"), Path("/kaggle/working/out")
# always copy: a reused session can hold an older bundle's code in rh (data/ and runs/ outputs are kept)
shutil.copytree(src, RH, dirs_exist_ok=True)
os.chdir(RH); sys.path.insert(0, str(RH))
(RH / "runs").mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
subprocess.run('pip install -q "transformers>=5" peft accelerate sentencepiece protobuf pyarrow',
               shell=True, check=True)
PY = sys.executable
HARVEST = "data/harvest_full/harvest.parquet"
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
REMOTE, EXP = "gdrive:review-heist/kaggle", "quick"
remotes = subprocess.run(["rclone", "listremotes"], capture_output=True, text=True).stdout.split()
assert "gdrive:" in remotes, (f"RCLONE_CONF has remotes {remotes}, need a [gdrive] section. "
                              "If the paste lost its line breaks, store base64 -w0 of the file instead.")
probe = OUT / "_probe.txt"; probe.write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
r = subprocess.run(["rclone", "copyto", str(probe), f"{REMOTE}/{EXP}/_probe.txt"], capture_output=True, text=True)
assert r.returncode == 0, "Drive write failed (token expired? client_id retired?):\n" + r.stderr[-1500:]
print("Drive OK:", f"{REMOTE}/{EXP}")
D = OUT / EXP; (D / "artifacts").mkdir(parents=True, exist_ok=True); (D / "runs").mkdir(exist_ok=True)

def upload():
    for f in glob.glob("runs/q_*") + glob.glob("runs/*_q_*.json") + glob.glob("runs/*blend_search.json") + \
             glob.glob("runs/*tune_blend.json") + glob.glob("runs/*predict_kaggle_quick.json"):
        shutil.copy2(f, D / "runs")
    subprocess.run(["rclone", "copy", str(D), f"{REMOTE}/{EXP}", "--exclude", "*.safetensors",
                    "--exclude", "*.bin"], check=True)

def keep(d):  # artifact dir -> out/quick/artifacts (probabilities only, no weights)
    dst = D / "artifacts" / Path(d).name; dst.mkdir(parents=True, exist_ok=True)
    for f in ["oof.parquet", "test_probs.parquet", "tune.json"]:
        if (Path(d) / f).exists():
            shutil.copy2(Path(d) / f, dst / f)


# %% [markdown]
# ## Baseline check (equal blend of the 5 provided members must give OOF 0.8064)


# %%
import numpy as np
from model.artifacts import PCOLS, load_artifact
from model.cv import macro_f1, per_class_f1
from model.data import CLASSES
from model.tune import apply_bias

BEST = json.loads(Path("BEST_BLEND.json").read_text())["members"]
def oof_of(d): return load_artifact(d)[0].sort_values("id").reset_index(drop=True)
def scores(dirs):
    o = [oof_of(d) for d in dirs]
    pred = apply_bias(np.mean([x[PCOLS].to_numpy() for x in o], 0), [0, 0, 0])
    return macro_f1(o[0]["label"], pred), per_class_f1(o[0]["label"], pred)
base_f1, base_pc = scores(BEST)
print(f"baseline OOF {base_f1:.4f}", {k: round(v, 3) for k, v in base_pc.items()})
assert abs(base_f1 - 0.8064) < 0.001, "baseline not reproduced: wrong bundle / folds?"


# %% [markdown]
# ## Train: XLM-R large seed 13 + mmBERT seed 13 (1 fold per GPU, longest jobs first), char TF-IDF on CPU
# mmBERT uses 4 epochs. Its best checkpoint was always within epochs 1.5–5.5 in the local runs.
# XLM-R large keeps 6 epochs, because its best checkpoint was often the last step.


# %%
from huggingface_hub import HfApi, snapshot_download
MODELS = {  # name: (model id, args); listed longest first
    "q_xlmrl_s13": ("FacebookAI/xlm-roberta-large", ["--lr", "1e-5", "--batch", "16", "--seeds", "13"]),
    "q_mmbert_s13": ("jhu-clsp/mmBERT-base", ["--lr", "3e-5", "--batch", "32", "--epochs", "4",
                                              "--seeds", "13"]),
}
REV = {}
for n, (m, _) in MODELS.items():
    REV[n] = HfApi().model_info(m).sha
    snapshot_download(m, revision=REV[n], allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"])
print(f"models ready at {minutes():.1f} min", REV)

cpu = subprocess.Popen([PY, "-m", "model.baseline", "--harvest", HARVEST, "--analyzer", "char", "--no-word",
                        "--C", "10", "--name", "q_char_tfidf"],
                       stdout=open("runs/q_char_tfidf.log", "w"), stderr=subprocess.STDOUT)

def ft(gpu, name, k):
    m, args = MODELS[name]
    cmd = [PY, "-m", "model.finetune", "--allow-pretrained", "--harvest", HARVEST, "--holdout", "",
           "--name", f"{name}_k{k}", "--folds", str(k), "--model", m, "--revision", REV[name], *args]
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
        if n == "q_xlmrl_s13" and len([1 for (a, _) in took if a == n]) == 1:
            proj = minutes() + 2 * took[(n, k)]
            print(f"   projected end of XLM-R large: ~{proj:.0f} min (soft {SOFT_MIN}, hard {HARD_MIN})")
    if minutes() > SOFT_MIN:   # drop mmBERT, keep XLM-R going
        queue = [j for j in queue if j[0] != "q_mmbert_s13"]
        for g, (n, k, p, _) in list(running.items()):
            if n == "q_mmbert_s13":
                p.kill(); del running[g]; print(f"[soft deadline] dropped {n} fold {k}")
    if minutes() > HARD_MIN:   # stop everything, blend with what is finished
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
cpu.wait()
m = re.findall(r"^artifacts: (.*)$", Path("runs/q_char_tfidf.log").read_text(), re.M)
CHAR = m[-1] if cpu.returncode == 0 and m else None
if CHAR:
    keep(CHAR)
else:   # never lose the GPU work over the CPU model
    print("[char TF-IDF failed, blending without it]\n" + Path("runs/q_char_tfidf.log").read_text()[-1500:])
upload()
print(f"training finished at {minutes():.1f} min; new members:", list(NEW) + (["q_char_tfidf"] if CHAR else []))


# %% [markdown]
# ## Blend: equal weights unless family weights win by > 0.002 OOF under the nested check
# The nested check picks weights on 4 folds and scores the 5th. After that come `model.tune`
# (bias is kept only if the nested check supports it) and `model.predict`, which validates the CSV.


# %%
fam = {"tfidf": [BEST[0]], "mmbert": BEST[1:3] + ([NEW["q_mmbert_s13"]] if "q_mmbert_s13" in NEW else []),
       "xlmrl": BEST[3:5] + ([NEW["q_xlmrl_s13"]] if "q_xlmrl_s13" in NEW else [])}
if CHAR:
    fam["chartfidf"] = [CHAR]
r = subprocess.run([PY, "-m", "model.blend_search", *[f"--family={k}={','.join(v)}" for k, v in fam.items()],
                    "--grid", "0", "0.5", "1", "2", "--min-gain", "0.002", "--out", str(D / "blend_search.json")],
                   capture_output=True, text=True, check=True)
print(r.stdout)
bs = json.loads((D / "blend_search.json").read_text())
cmd = [PY, "-m", "model.tune", *bs["members"]] + (["--weights", *map(str, bs["weights"])] if bs["mode"] == "weighted" else [])
r = subprocess.run(cmd, capture_output=True, text=True, check=True)
blend_dir = re.findall(r"^blend dir: (.*)$", r.stdout, re.M)[-1]
spec = json.loads(Path(blend_dir, "tune.json").read_text())
p = subprocess.run([PY, "-m", "model.predict", blend_dir, "--name", "kaggle_quick"], capture_output=True, text=True)
print(p.stdout, p.stderr[-1500:])
assert p.returncode == 0 and p.stdout.startswith("OK"), "submission failed validation"
keep(blend_dir)
shutil.copy2("submissions/out/kaggle_quick.csv", D / "submission.csv")

o = load_artifact(blend_dir)[0]  # the blended OOF
pc = per_class_f1(o["label"], apply_bias(o[PCOLS].to_numpy(), [0, 0, 0]))
fmt = lambda d: " / ".join(f"{d[c]:.3f}" for c in CLASSES)
rows = []
for n, d in [*NEW.items()] + ([("q_char_tfidf", CHAR)] if CHAR else []):
    s, c = scores([d])
    t = sum(v for (a, _), v in took.items() if a == n)
    rows.append(f"| {n} | `{Path(d).name}` | {s:.4f} | {fmt(c)} | {t:.1f} |")
md = f"""# quick run ({minutes():.0f} min)

**Blend OOF macro-F1 {spec['untuned']:.4f}** (untuned; nested_tuned {spec['nested_tuned']:.4f}), baseline 0.8064 ({spec['untuned'] - 0.8064:+.4f}).
Per-class F1 neg / neu / pos: {fmt(pc)} (baseline {fmt(base_pc)}). Bias {spec['bias']}.
Blend search: {bs['mode']} (equal {bs['equal']:.4f}, nested-weighted {bs['nested_weighted']:.4f}, family weights {bs['family_weights']}).
Submission: `submission.csv` ({p.stdout.strip()}). Not submitted.

Members (weights): {', '.join(f'`{Path(m).name}` ({w})' for m, w in zip(bs['members'], bs['weights']))}

| new model | artifact | OOF macro-F1 | F1 neg / neu / pos | GPU min (sum of folds) |
|---|---|---|---|---|
{chr(10).join(rows)}

Revisions: {json.dumps(REV)}. Failed folds: {failed or 'none'}. Blend dir: `{Path(blend_dir).name}`.
"""
(D / "SUMMARY.md").write_text(md)
upload()
print(md)
