"""Source of kaggle/experiments.ipynb (build: python kaggle/build_notebooks.py)."""

# %% [markdown]
# # Review Heist: blend experiments on 2× T4
#
# Implements `kaggle/EXPERIMENT_PROMPT.md`. Run it with **Save & Run All (commit)** so it keeps going after the browser closes.
# Notebook settings: GPU T4 ×2, Internet on, the private dataset `review-heist-bundle` attached, and the Secret `RCLONE_CONF` attached.
#
# * Each training unit (one 5-fold run) is uploaded to `gdrive:review-heist/kaggle/<exp>/` as soon as it finishes.
# * The notebook can be resumed: `_state.json` on Drive lists the finished units. A new session restores their artifacts and skips them.
# * Comparisons use OOF macro-F1 on the fixed folds only. The public LB is never used.


# %%
import glob, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

T0 = time.time()
BUDGET_H = 11.3                      # Kaggle stops sessions at 12 h; leave time for the final blend + upload
def hours_left(): return BUDGET_H - (time.time() - T0) / 3600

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
print("bundle", src, "| GPUs", GPUS)
assert GPUS, "no GPU: set Accelerator = GPU T4 x2"


# %% [markdown]
# ## rclone → Google Drive (the secret is never printed)


# %%
from kaggle_secrets import UserSecretsClient
conf = Path("/root/.config/rclone/rclone.conf"); conf.parent.mkdir(parents=True, exist_ok=True)
import base64, binascii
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
REMOTE = "gdrive:review-heist/kaggle"
# fail now, not after hours of training: the remote must exist and accept a write
remotes = subprocess.run(["rclone", "listremotes"], capture_output=True, text=True).stdout.split()
assert "gdrive:" in remotes, (f"RCLONE_CONF has remotes {remotes}, need a [gdrive] section. "
                              "If the paste lost its line breaks, store base64 -w0 of the file instead.")
probe = OUT / "_probe.txt"; probe.write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
r = subprocess.run(["rclone", "copyto", str(probe), f"{REMOTE}/_probe.txt"], capture_output=True, text=True)
assert r.returncode == 0, "Drive write failed (token expired? client_id retired?):\n" + r.stderr[-1500:]
print("Drive OK:", REMOTE)

def upload(exp):
    subprocess.run(["rclone", "copy", str(OUT / exp), f"{REMOTE}/{exp}",
                    "--exclude", "*.safetensors", "--exclude", "*.bin"], check=True)


# %% [markdown]
# ## Helpers: training units, state, scoring, export


# %%
import numpy as np
from model.artifacts import PCOLS, load_artifact
from model.cv import macro_f1, per_class_f1
from model.data import CLASSES
from model.tune import apply_bias, blend, nested_bias_gain

STATE_F = OUT / "_state.json"
subprocess.run(["rclone", "copyto", f"{REMOTE}/_state.json", str(STATE_F)])  # absent on first run: ok
STATE = json.loads(STATE_F.read_text()) if STATE_F.exists() else {"units": {}, "skipped": {}}

def save_state():
    STATE_F.write_text(json.dumps(STATE, indent=2))
    subprocess.run(["rclone", "copyto", str(STATE_F), f"{REMOTE}/_state.json"], check=True)

# restore artifacts of units finished in an earlier session
for u in STATE["units"].values():
    d = Path(u["artifact"])
    if not d.exists():
        subprocess.run(["rclone", "copy", f"{REMOTE}/{u['exp']}/artifacts/{d.name}", str(d)], check=True)

BEST = json.loads(Path("BEST_BLEND.json").read_text())["members"]
BASE_XLMRL_S42 = 0.7962          # provided XLM-R large seed 42: the reference for single-seed variants

def revision(model):
    if Path(model).is_dir():
        return "auto"            # finetune.py pins local dirs as local-<weights sha256>
    from huggingface_hub import HfApi
    return HfApi().model_info(model).sha

def prefetch(model, rev):
    if not Path(model).is_dir():
        from huggingface_hub import snapshot_download
        snapshot_download(model, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.model",
                                                               "*.txt", "*.py"])

def ft(gpu, name, k, args, extra=()):
    log = open(f"runs/{name}_k{k}.log", "w")
    cmd = [PY, "-m", "model.finetune", "--allow-pretrained", "--harvest", HARVEST, "--holdout", "",
           "--name", f"{name}_k{k}", "--folds", str(k), *args, *extra]
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})

def fold_artifact(name, k):
    m = re.findall(r"^artifacts: (.*)$", Path(f"runs/{name}_k{k}.log").read_text(), re.M)
    if not m:
        raise RuntimeError(f"no artifact in runs/{name}_k{k}.log:\n" +
                           Path(f"runs/{name}_k{k}.log").read_text()[-3000:])
    return m[-1]

def run_folds(name, args, folds, per_fold_extra=None):
    """One process per fold, one fold per GPU at a time. Returns {fold: artifact dir}."""
    queue, running = list(folds), {}
    try:
        while queue or running:
            for g in GPUS:
                if g not in running and queue:
                    k = queue.pop(0)
                    running[g] = (k, ft(g, name, k, args, (per_fold_extra or {}).get(k, ())))
            for g, (k, p) in list(running.items()):
                if p.poll() is not None:
                    del running[g]
                    if p.returncode:
                        raise RuntimeError(f"{name} fold {k} failed:\n" +
                                           Path(f"runs/{name}_k{k}.log").read_text()[-3000:])
            time.sleep(15)
    finally:
        for _, p in running.values():
            p.kill()
    return {k: fold_artifact(name, k) for k in folds}

def score(d):
    oof = load_artifact(d)[0]
    pred = apply_bias(oof[PCOLS].to_numpy(), [0, 0, 0])
    return macro_f1(oof["label"], pred), per_class_f1(oof["label"], pred)

_OOF = {}
def blend_eval(dirs, weights=None):
    for d in dirs:
        if d not in _OOF:
            _OOF[d] = load_artifact(d)[0].sort_values("id").reset_index(drop=True)
    b = blend([_OOF[d] for d in dirs], weights or [1.0] * len(dirs))
    n = nested_bias_gain(b)
    return {**n, "per_class": per_class_f1(b["label"], apply_bias(b[PCOLS].to_numpy(), [0, 0, 0]))}

from model.tune import _fast_macro_f1
_P = {}
def _probs(d):
    if d not in _P:
        o = load_artifact(d)[0].sort_values("id").reset_index(drop=True)
        _P[d] = (o["id"].to_numpy(), o[PCOLS].to_numpy(), np.array([CLASSES.index(c) for c in o["label"]]))
    return _P[d]

def untuned(dirs, weights=None):
    w = np.asarray(weights or [1.0] * len(dirs), float)
    ids, _, y = _probs(dirs[0])
    for d in dirs[1:]:
        assert (_probs(d)[0] == ids).all(), "artifacts don't share ids: same folds?"
    p = sum(wi * _probs(d)[1] for wi, d in zip(w, dirs)) / w.sum()
    return _fast_macro_f1(y, p.argmax(1))

def greedy(cands, min_gain=0.0005):
    """Forward selection, equal weights, by untuned OOF macro-F1."""
    chosen, cur = [], -1.0
    while True:
        trials = [(untuned(chosen + [d]), d) for d in cands if d not in chosen]
        if not trials:
            return chosen
        s, d = max(trials)
        if chosen and s <= cur + min_gain:
            return chosen
        chosen, cur = chosen + [d], s

def update_best():
    global BEST_SO_FAR
    cands = BEST + [u["artifact"] for u in STATE["units"].values()]
    opts = [BEST, greedy(cands), cands]
    m = max(opts, key=untuned)
    BEST_SO_FAR = {"members": m, "weights": [1.0] * len(m), **blend_eval(m), "bias": None}

def unit(exp, name, model, args, ref=BASE_XLMRL_S42, fold_dirs=None, per_fold_extra=None, need_h=1.0):
    """Train <model> 5-fold (or finish the folds missing from fold_dirs), merge, record, export, upload."""
    if name in STATE["units"]:
        print(f"[skip] {name}: done in an earlier session"); return STATE["units"][name]
    if hours_left() < need_h:
        return skip(exp, name, f"time budget: {hours_left():.1f} h left, needs ~{need_h} h")
    t = time.time()
    rev = revision(model); prefetch(model, rev)
    full = ["--model", model, "--revision", rev, *args]
    dirs = dict(fold_dirs or {})
    dirs.update(run_folds(name, full, [k for k in range(5) if k not in dirs], per_fold_extra))
    with open(f"runs/{name}.log", "w") as log:
        subprocess.run([PY, "-m", "model.merge_folds", "--name", name, *[dirs[k] for k in range(5)]],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    art = re.findall(r"^artifacts: (.*)$", Path(f"runs/{name}.log").read_text(), re.M)[-1]
    rec = json.loads(Path(sorted(glob.glob(f"runs/*_{name}_k0.json"))[-1]).read_text())
    f1, pc = score(art)
    u = {"exp": exp, "name": name, "model": model, "args": args, "revision": rec["params"]["revision"],
         "artifact": art, "fold_dirs": {str(k): v for k, v in dirs.items()},
         "oof": f1, "per_class": pc, "ref": ref, "beats_ref": f1 > ref,
         "with_baseline": blend_eval(BEST + [art]), "wall_min": round((time.time() - t) / 60, 1)}
    STATE["units"][name] = u
    update_best(); export(exp); save_state()
    print(f"{name}: OOF {f1:.4f} (ref {ref:.4f}) neutral {pc['neutral']:.3f} | baseline5+this "
          f"untuned {u['with_baseline']['untuned']:.4f} nested {u['with_baseline']['nested_tuned']:.4f}")
    return u

def skip(exp, name, reason):
    STATE["skipped"][name] = {"exp": exp, "reason": reason}
    print(f"[skipped] {name}: {reason}")
    export(exp); save_state()
    return None

def copy_artifact(d, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for f in ["oof.parquet", "test_probs.parquet", "holdout_probs.parquet", "tune.json"]:
        if (Path(d) / f).exists():
            shutil.copy2(Path(d) / f, dst / f)

def fmt_pc(pc): return " / ".join(f"{pc[c]:.3f}" for c in CLASSES)

def summary_md(exp, units, best):
    L = [f"# {exp}\n", "| unit | model | args | revision | OOF macro-F1 | F1 neg / neu / pos | "
         "vs ref | baseline5+unit untuned / nested | wall min |", "|---|---|---|---|---|---|---|---|---|"]
    for u in units:
        wb = u["with_baseline"]
        L.append(f"| {u['name']} | `{u['model']}` | `{' '.join(u['args'])}` | `{u['revision'][:16]}` | "
                 f"{u['oof']:.4f} | {fmt_pc(u['per_class'])} | {u['oof'] - u['ref']:+.4f} | "
                 f"{wb['untuned']:.4f} / {wb['nested_tuned']:.4f} | {u['wall_min']} |")
    sk = {n: s for n, s in STATE["skipped"].items() if s["exp"] == exp}
    if sk:
        L += ["", "Skipped:"] + [f"- {n}: {s['reason']}" for n, s in sk.items()]
    if best:
        L += ["", "## Best blend so far", f"- members: {', '.join(Path(d).name for d in best['members'])}",
              f"- weights: {best['weights']}",
              f"- OOF untuned {best['untuned']:.4f} / nested_tuned {best['nested_tuned']:.4f} "
              f"(baseline 0.8064)", f"- per-class F1 (untuned) neg / neu / pos: {fmt_pc(best['per_class'])}"]
        if best.get("bias") is not None:
            L.append(f"- bias (neg, neu, pos): {best['bias']}")
    return "\n".join(L) + "\n"

BEST_SO_FAR = None
def export(exp, extra_files=()):
    d = OUT / exp
    units = [u for u in STATE["units"].values() if u["exp"] == exp]
    for u in units:
        copy_artifact(u["artifact"], d / "artifacts" / Path(u["artifact"]).name)
    (d / "runs").mkdir(parents=True, exist_ok=True)
    for n in [u["name"] for u in units] + [n for n, s in STATE["skipped"].items() if s["exp"] == exp]:
        for f in glob.glob(f"runs/*{n}*"):
            shutil.copy2(f, d / "runs")
    for f in extra_files:
        shutil.copy2(f, d / "runs")
    (d / "SUMMARY.md").write_text(summary_md(exp, units, BEST_SO_FAR))
    upload(exp)


# %% [markdown]
# ## 0. Reproduce the baseline blend (expect untuned OOF ≈ 0.8064)


# %%
r = subprocess.run([PY, "-m", "model.tune", *BEST], capture_output=True, text=True, check=True)
print(r.stdout[-1500:])
base = blend_eval(BEST)
print("baseline untuned", round(base["untuned"], 4), "nested", round(base["nested_tuned"], 4), base["per_class"])
assert abs(base["untuned"] - 0.8064) < 0.001, "baseline not reproduced: wrong bundle / folds?"
BEST_SO_FAR = {"members": BEST, "weights": [1.0] * 5, **base, "bias": None}
d = OUT / "exp0_baseline"; (d / "runs").mkdir(parents=True, exist_ok=True)
(d / "SUMMARY.md").write_text(f"# exp0_baseline\n\nReproduced: untuned {base['untuned']:.4f}, nested_tuned "
                              f"{base['nested_tuned']:.4f}, per-class {fmt_pc(base['per_class'])}\n\n```\n{r.stdout}\n```\n")
for f in sorted(glob.glob("runs/*tune_blend.json"))[-1:]:
    shutil.copy2(f, d / "runs")
upload("exp0_baseline")


# %% [markdown]
# ## 1. More XLM-R large seeds


# %%
XLMRL = "FacebookAI/xlm-roberta-large"
XARGS = ["--lr", "1e-5", "--batch", "16"]
for s in (13, 21):
    unit("exp1_xlmrl_seeds", f"e1_xlmrl_s{s}", XLMRL, [*XARGS, "--seeds", str(s)], need_h=1.0)


# %% [markdown]
# ## 2. XLM-R large training variants (seed 42, compared with the provided seed-42 run: 0.7962)


# %%
VARIANTS = {"ep8": ["--epochs", "8"], "len192": ["--max-len", "192"], "lr15": ["--lr", "1.5e-5"],
            "ls01": ["--label-smoothing", "0.1"], "cwbal": ["--class-weight", "balanced"]}
def xargs(*over):
    a = dict(zip(XARGS[::2], XARGS[1::2]))
    for o in over:
        a.update(dict(zip(o[::2], o[1::2])))
    return [x for kv in a.items() for x in kv]
for v, over in VARIANTS.items():
    unit("exp2_xlmrl_variants", f"e2_xlmrl_{v}", XLMRL, xargs(over), need_h=1.3)
winners = [v for v in VARIANTS if STATE["units"].get(f"e2_xlmrl_{v}", {}).get("beats_ref")]
print("variants beating seed-42 reference:", winners)
if len(winners) >= 2:   # combine the winning changes once
    unit("exp2_xlmrl_variants", "e2_xlmrl_" + "_".join(winners), XLMRL,
         xargs(*[VARIANTS[v] for v in winners]), need_h=1.3)


# %% [markdown]
# ## 3. Other encoders: screen on fold 0 (both GPUs in parallel), full 5-fold only if fold-0 macro-F1 ≥ 0.79
# mmBERT is already a blend member (0.785 OOF), so it skips the screen and gets one more seed directly.


# %%
from huggingface_hub import HfApi
SCREEN = {"e3_mdeberta": ("microsoft/mdeberta-v3-base", ["--precision", "fp32", "--lr", "2e-5"]),
          "e3_me5l": ("intfloat/multilingual-e5-large", ["--lr", "1e-5", "--batch", "16"]),
          "e3_twxlmrl": ("cardiffnlp/twitter-xlm-roberta-large-2022", ["--lr", "1e-5", "--batch", "16"])}
STATE["skipped"].setdefault("e3_camembertav2", {"exp": "exp3_encoders", "reason":
    "tried locally: OOF 0.771, weaker on holdout (low priority per prompt)"})
todo = {}
for n, (m, a) in SCREEN.items():
    if n in STATE["units"] or n in STATE["skipped"]:
        continue
    try:
        HfApi().model_info(m)
        todo[n] = (m, a)
    except Exception as e:
        skip("exp3_encoders", n, f"{m} not available on the Hub ({type(e).__name__})")

screens = STATE.setdefault("screens", {})
pending = [n for n in todo if n not in screens]
while pending and hours_left() > 1.5:
    batch, pending = pending[:len(GPUS)], pending[len(GPUS):]
    procs = []
    for g, n in zip(GPUS, batch):
        m, a = todo[n]; rev = revision(m); prefetch(m, rev)
        procs.append((n, ft(g, n, 0, ["--model", m, "--revision", rev, *a])))
    for n, p in procs:
        p.wait()
        if p.returncode:
            skip("exp3_encoders", n, "fold-0 run failed: " + Path(f"runs/{n}_k0.log").read_text()[-300:])
            continue
        d0 = fold_artifact(n, 0)
        oof0 = load_artifact(d0)[0]
        f0 = macro_f1(oof0["label"], apply_bias(oof0[PCOLS].to_numpy(), [0, 0, 0]))
        screens[n] = {"fold0_macro_f1": f0, "fold0_dir": d0}
        print(f"{n}: fold-0 macro-F1 {f0:.4f}")
    save_state()
for n, (m, a) in todo.items():
    sc = screens.get(n)
    if sc is None:
        skip("exp3_encoders", n, f"fold-0 screen not run: {hours_left():.1f} h left")
        continue
    if sc["fold0_macro_f1"] < 0.79:
        if n not in STATE["skipped"]:
            skip("exp3_encoders", n, f"fold-0 macro-F1 {sc['fold0_macro_f1']:.4f} < 0.79")
    else:   # reuse the fold-0 run, train folds 1-4 with identical args
        unit("exp3_encoders", n, m, a, fold_dirs={0: sc["fold0_dir"]}, need_h=1.0)
unit("exp3_encoders", "e3_mmbert_s13", "jhu-clsp/mmBERT-base", ["--lr", "3e-5", "--seeds", "13"],
     ref=0.785, need_h=0.5)
export("exp3_encoders")


# %% [markdown]
# ## 4. Task-adaptive pretraining (MLM on harvest + test text, no labels) → fine-tune XLM-R large


# %%
TAPT = "/kaggle/working/tapt_xlmrl"
if "e4_tapt_xlmrl" not in STATE["units"] and hours_left() > 1.6:
    if not Path(TAPT, "config.json").exists():
        with open("runs/e4_tapt_pretrain.log", "w") as log:
            subprocess.run([PY, "-m", "model.tapt", "--model", XLMRL, "--out", TAPT, "--epochs", "3",
                            "--lr", "5e-5", "--mlm-prob", "0.15"], stdout=log, stderr=subprocess.STDOUT,
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"}, check=True)
    print(Path("runs/e4_tapt_pretrain.log").read_text()[-400:])
    unit("exp4_tapt", "e4_tapt_xlmrl", TAPT, XARGS, need_h=1.0)
elif "e4_tapt_xlmrl" not in STATE["units"]:
    skip("exp4_tapt", "e4_tapt_xlmrl", f"time budget: {hours_left():.1f} h left")
if glob.glob("runs/*tapt_xlm-roberta-large.json"):
    export("exp4_tapt", extra_files=glob.glob("runs/*tapt_xlm-roberta-large.json"))


# %% [markdown]
# ## 5. Pseudo-labelling (leak-free per fold)
# Validation fold *k* gets pseudo-labels only from the **fold-*k* models of this session's XLM-R-large runs**. Those models never trained on fold *k*'s rows. Labels from the full 5-fold blend would let validation-row information leak back into training and inflate the OOF score.
# The selected rows are test rows with max prob ≥ 0.95. They go into the training part of fold *k* only. OOF is scored on the original rows only.


# %%
src_units = [u for u in STATE["units"].values()
             if u["model"] in (XLMRL, TAPT) and all(Path(d).exists() for d in u["fold_dirs"].values())]
if "e5_pseudo_xlmrl" in STATE["units"]:
    pass
elif not src_units:
    skip("exp5_pseudo", "e5_pseudo_xlmrl", "no XLM-R large per-fold artifacts from this session")
elif hours_left() < 1.2:
    skip("exp5_pseudo", "e5_pseudo_xlmrl", f"time budget: {hours_left():.1f} h left")
else:
    print("pseudo-label sources:", [u["name"] for u in src_units])
    extra = {}
    for k in range(5):
        out = f"data/pseudo/e5_fold{k}.parquet"
        r = subprocess.run([PY, "-m", "model.pseudo_label", *[u["fold_dirs"][str(k)] for u in src_units],
                            "--min-prob", "0.95", "--out", out], capture_output=True, text=True, check=True)
        print(f"fold {k}:", r.stdout.strip().splitlines()[0])
        extra[k] = ["--extra-train", out]
    unit("exp5_pseudo", "e5_pseudo_xlmrl", XLMRL, XARGS, per_fold_extra=extra, need_h=1.2)
    (OUT / "exp5_pseudo" / "pseudo").mkdir(parents=True, exist_ok=True)
    for f in glob.glob("data/pseudo/e5_fold*.parquet"):
        shutil.copy2(f, OUT / "exp5_pseudo" / "pseudo")
    export("exp5_pseudo", extra_files=glob.glob("runs/*pseudo_label.json"))


# %% [markdown]
# ## 6. Blend search over all 5-fold artifacts (provided 5 + this session's)
# 1. Greedy forward selection with equal weights, ranked by untuned OOF. Ties go to nested_tuned.
# 2. Weights by coordinate ascent on the chosen set. They are kept only if they beat equal weights by more than 0.003 untuned OOF.
# 3. The winner goes through `model.tune`, which writes `tune.json` and picks the per-class bias with the nested check, and then through `model.predict`.


# %%
cands = BEST + [u["artifact"] for u in STATE["units"].values()]
key = lambda e: (round(e["untuned"], 6), e["nested_tuned"])
chosen = greedy(cands)
print("greedy:", [Path(d).name for d in chosen])
options = {"baseline5": (BEST, None), "greedy_equal": (chosen, None), "all_equal": (cands, None)}
w = [1.0] * len(chosen)
for _ in range(3):
    for i in range(len(w)):
        w[i] = max([0.0, 0.5, 1.0, 1.5, 2.0, 3.0], key=lambda v: untuned(
            chosen, w[:i] + [v] + w[i + 1:]) if sum(w[:i] + [v] + w[i + 1:]) > 0 else -1)
kept = [(d, x) for d, x in zip(chosen, w) if x > 0]
options["greedy_weighted"] = ([d for d, _ in kept], [x for _, x in kept])
res = {k: blend_eval(m, wt) for k, (m, wt) in options.items()}
for k, e in res.items():
    print(f"{k:16s} n={len(options[k][0]):2d} untuned {e['untuned']:.4f} nested {e['nested_tuned']:.4f} "
          f"neutral {e['per_class']['neutral']:.3f}")
eq = max(["baseline5", "greedy_equal", "all_equal"], key=lambda k: key(res[k]))
pick = "greedy_weighted" if res["greedy_weighted"]["untuned"] > res[eq]["untuned"] + 0.003 else eq
members, weights = options[pick]
print("picked:", pick)


# %% [markdown]
# ## FINAL: tune.json + validated submission + summary


# %%
cmd = [PY, "-m", "model.tune", *members] + (["--weights", *map(str, weights)] if weights else [])
r = subprocess.run(cmd, capture_output=True, text=True, check=True)
blend_dir = re.findall(r"^blend dir: (.*)$", r.stdout, re.M)[-1]
spec = json.loads(Path(blend_dir, "tune.json").read_text())
p = subprocess.run([PY, "-m", "model.predict", blend_dir, "--name", "kaggle_best"],
                   capture_output=True, text=True)
print(p.stdout, p.stderr[-2000:])
assert p.returncode == 0 and p.stdout.startswith("OK"), "submission failed validation"
BEST_SO_FAR = {"members": members, "weights": weights or [1.0] * len(members), **res[pick],
               "bias": spec["bias"]}
F = OUT / "FINAL"; (F / "runs").mkdir(parents=True, exist_ok=True)
copy_artifact(blend_dir, F / "artifacts" / Path(blend_dir).name)
shutil.copy2("submissions/out/kaggle_best.csv", F / "submission.csv")
for f in sorted(glob.glob("runs/*tune_blend.json"))[-1:] + sorted(glob.glob("runs/*predict_kaggle_best.json"))[-1:]:
    shutil.copy2(f, F / "runs")
rows = [f"| {k} | {len(options[k][0])} | {e['untuned']:.4f} | {e['nested_tuned']:.4f} | {fmt_pc(e['per_class'])} |"
        for k, e in res.items()]
units = list(STATE["units"].values())
md = summary_md("FINAL", units, BEST_SO_FAR)
md = md.replace("# FINAL\n", f"# FINAL\n\nBest blend: **{pick}**. OOF untuned {res[pick]['untuned']:.4f} "
                f"(baseline 0.8064, {res[pick]['untuned'] - 0.8064:+.4f}), nested_tuned "
                f"{res[pick]['nested_tuned']:.4f}, bias {spec['bias']}.\nBlend dir: `{blend_dir}` "
                f"(tune.json in artifacts/). Validated submission: `submission.csv` "
                f"({p.stdout.strip()}).\n\nMember dirs (as in `data/artifacts/` and "
                f"`<exp>/artifacts/`):\n" + "\n".join(f"- `{Path(m).name}` (w={wt})" for m, wt in
                zip(members, weights or [1.0] * len(members))) +
                "\n\n| blend option | n | untuned | nested_tuned | F1 neg / neu / pos |\n|---|---|---|---|---|\n"
                + "\n".join(rows) + "\n\n## All units\n")
md += "\nNot run: fresh-data check (`model.eval_fresh`). It needs the models to predict "
md += "`data/fresh/fresh_test.csv` at training time, and weights are not kept.\n"
(F / "SUMMARY.md").write_text(md)
upload("FINAL")
print(md)
