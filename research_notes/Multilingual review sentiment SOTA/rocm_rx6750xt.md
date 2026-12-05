# Fine-tuning HF encoders locally on AMD RX 6750 XT (gfx1031, 12 GB) with ROCm + PyTorch (as of Dec 2026)

Note on the state of things: AMD has renumbered ROCm. Since ROCm 7.14, ROCm is built and released through "TheRock". The current docs are for ROCm Core SDK 10.x: 10.2.0 is the latest, and it pairs with PyTorch 2.15.0. Many community guides still refer to ROCm 6.4.x and 7.2.x (the "legacy" stream). Treat anything that mentions ROCm 6.x or older as possibly outdated.

## 1. Install path: wheels, system ROCm vs bundled, HSA_OVERRIDE_GFX_VERSION, Arch/CachyOS

### Takeaway
gfx1031 (RX 6700/6750 XT) is still not an officially supported ROCm target. AMD lists only gfx1030, as Radeon PRO W6800/V620. The pytorch.org ROCm wheels and AMD's gfx1030 wheels ship gfx1030 kernels only, so you still need `HSA_OVERRIDE_GFX_VERSION=10.3.0`. As of Nov 2026 a confirmed report shows the override working with torch 2.14.1+rocm7.2, covering fp16 matmul and SDPA. The easiest path is a uv venv on Python 3.11 that pulls torch from a ROCm wheel index. That wheel bundles its own ROCm userspace, so you need only the kernel amdgpu driver plus group membership, not a system ROCm. Arch's `python-pytorch-rocm` 2.15.0 is the system-package alternative, but it can't be used inside a uv venv on Python 3.11.

### Cited Findings
- AMD's latest release notes are titled "ROCm Core SDK" and refer to ROCm 10.2.0. They say "Since ROCm 7.14, ROCm uses TheRock as its build and release system" and that GPUs missing from the support table "might be community-enabled through TheRock nightly builds". The release enables PyTorch 2.15.0, replacing 2.12.0. — [ROCm release notes (latest)](https://rocm.docs.amd.com/en/latest/_sources/about/release-notes.md)
- AMD's current PyTorch install page uses a pip "device extra" per GPU family on a shared index. RDNA2 appears only as **gfx1030** (Radeon PRO W6800 / V620). No consumer RX 6000 cards are listed, and gfx1031/gfx1032 are absent. Indexes and versions:
  - `https://repo.amd.com/rocm/whl-multi-arch/`: ROCm 7.14.0/7.14.1, torch 2.10–2.12, gfx1030 listed.
  - `https://stable.repo.amd.com/rocm/whl-next/`: ROCm 10.0/10.1/10.2. gfx1030 is listed only under 10.0.0 (torch 2.11–2.13).
  - Example: `python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1030]==2.13.0+rocm10.0.0" "torchvision[device-gfx1030]==0.28.0+rocm10.0.0" "torchaudio==2.11.0.2+rocm10.0.0"`
  - Example: `python -m pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ "torch[device-gfx1030]==2.12.0+rocm7.14.1" "torchvision[device-gfx1030]==0.27.0+rocm7.14.1" "torchaudio==2.11.0+rocm7.14.1"`
  - The venv steps cover Python 3.11 through 3.14.
  — [AMD AI ecosystem: PyTorch install](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html)
- The older AMD Linux install page now redirects to the page above. Its command uses the pytorch.org nightly index: `pip3 install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/rocm7.2`. It notes that the ROCm version on offer differs between Stable and Nightly, and that newer releases usually appear in Nightly first. — [ROCm install-on-linux: PyTorch](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/3rd-party/pytorch-install.html)
- A 2026 guide gives the stable pytorch.org ROCm command as `pip install torch --index-url https://download.pytorch.org/whl/rocm7.2`. — [InsiderLLM, updated Nov 27 2026](https://insiderllm.com/guides/rocm-not-detecting-gpu-amd-fix/)
- **Key gfx1031 evidence (Nov 2026):** An RX 6700 XT (gfx1031) user ran torch 2.11.0+rocm7.2 and 2.14.1+rocm7.2 on ROCm 7.2.4. The torch arch list contained **gfx1030 only**, and the first GPU op segfaulted (exit 139). Setting `HSA_OVERRIDE_GFX_VERSION=10.3.0` fixed it: fp16 matmul, conv2d, **SDPA**, groupnorm and pinned copies all worked. With the override, the default `ROCBLAS_USE_HIPBLASLT=1` printed harmless "rocblaslt error" lines, and `ROCBLAS_USE_HIPBLASLT=0` silences them. Unsloth now auto-maps gfx1031/1032/1034 to gfx1030. — [unsloth issue #17147](https://github.com/unslothai/unsloth/issues/17147)
- InsiderLLM describes the RX 6700 XT / 6750 XT (gfx1031) as having "No Tensile library, override required". It calls 10.3.0 a safe override (gfx1031/1032 → gfx1030) and says cross-generation overrides (e.g. 11.0.0) are unsafe. It also claims that the override "causes SIGSEGV crashes on gfx1031/gfx1032 with ROCm 6.4.3+" with "no confirmed fix in the ROCm 7.2.x line", and suggests ROCm 6.4.1 as a fallback. It cites no issue for this claim. — [InsiderLLM](https://insiderllm.com/guides/rocm-not-detecting-gpu-amd-fix/). **This conflicts with** the Nov 2026 unsloth report, where torch+rocm7.2 with the override worked ([#17147](https://github.com/unslothai/unsloth/issues/17147)).
- Community Windows builds with native gfx1031 rocBLAS (ROCm 7.15, RX 6750 XT) exist, which shows that native gfx1031 kernels can be built. — [Level1Techs guide](https://forum.level1techs.com/t/guide-poc-native-vllm-rocm-7-15-on-windows-11-for-amd-rx-6750-xt-rdna2-no-wsl2-54-2-tok-s/253889)
- Arch Linux: `python-pytorch-rocm` **2.15.0-2** is in [extra]. It was built 2026-11-08 and depends on rocm-hip-sdk, hipblaslt, miopen-hip, python-aotriton and related packages. — [archlinux.org package page](https://archlinux.org/packages/extra/x86_64/python-pytorch-rocm/). An old (2023) bug asked Arch to add gfx1031 to the PyTorch arch list, and its outcome is unknown — [FS#80033](https://bugs.archlinux.org/task/80033). For source builds, `PYTORCH_ROCM_ARCH` selects the target arch — [AMD install page](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/3rd-party/pytorch-install.html).
- Permissions and sanity checks: run `sudo usermod -a -G render,video $USER` and then log out and back in. Confirm with `groups`, `lsmod | grep amdgpu`, `ls -la /dev/kfd` (should show `crw-rw----`), `rocminfo` (lists the GPU agent) and `rocminfo | grep gfx`. — [InsiderLLM](https://insiderllm.com/guides/rocm-not-detecting-gpu-amd-fix/); [AMD install page](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/3rd-party/pytorch-install.html)

### Inferences
- Recommended path for this machine (CachyOS, uv, Python 3.11): `uv venv -p 3.11`, then install torch from a ROCm wheel index. Pin the index in `pyproject.toml` with `[[tool.uv.index]]` plus `explicit = true` and `[tool.uv.sources] torch = { index = "pytorch-rocm" }`. Either use `https://download.pytorch.org/whl/rocm7.2`, which follows the most widely tested path for gfx1031+override, or AMD's `stable.repo.amd.com/rocm/whl-next` with `torch[device-gfx1030]==2.13.0+rocm10.0.0`. Export `HSA_OVERRIDE_GFX_VERSION=10.3.0` before Python starts. The pip wheels bundle the ROCm runtime libraries, so a system ROCm is only needed for `rocminfo`. On Arch that comes from the `rocminfo` package. This is inferred from how the wheels are packaged and wasn't verified for 10.x wheels.
- Arch's system `python-pytorch-rocm` is built against the system Python, which on Arch/CachyOS is newer than 3.11. A Python 3.11 uv venv therefore can't use it. Only use it with a `--system-site-packages` venv on the system Python.
- Kernels compiled for gfx1030 are ISA-compatible with gfx1031, which is why the override works (secondary source: [localaimaster](https://localaimaster.com/blog/rocm-unsupported-gpu-hsa-override)).
- Quick check:

  ```python
  import torch
  print(torch.__version__, torch.version.hip, torch.cuda.is_available(), torch.cuda.get_device_name(0))
  x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
  (x @ x).sum().item()
  ```

  A segfault on the matmul means the override is missing.

### Gaps
- No primary source confirms whether ROCm 10.1/10.2 wheels still ship a gfx1030 device extra. The AMD page lists gfx1030 only under 10.0.0, which may mean RDNA2 was quietly dropped from the newest wheels. Unverified.
- I couldn't render the current pytorch.org "stable ROCm" index version for torch 2.15 because the page is JS-rendered. `rocm7.2` is confirmed only from secondary sources.
- The Arch wiki was blocked by bot protection. I found nothing CachyOS-specific, and I can't confirm whether Arch's PKGBUILD includes gfx1031 in `PYTORCH_ROCM_ARCH`.
- The "segfault with override on ROCm ≥6.4.3" claim has no primary issue link, and it conflicts with the newer evidence.

## 2. Mixed precision (fp16 vs bf16) and attention implementation on RDNA2

### Takeaway
fp16 autocast works on gfx1031 with the override, and fp16 matmul is confirmed. bf16 is a supported dtype on RDNA2, but RDNA2 has no dedicated bf16 matrix hardware and AMD's own tables conflict on the point, so bf16 should run but expect it to be slower than fp16. For mDeBERTa-v3, avoid fp16. Use bf16 if it benchmarks acceptably, otherwise fp32. SDPA executes on gfx1031+override, but the flash/mem-efficient (AOTriton) kernels target newer archs. Use `attn_implementation="sdpa"`, which falls back to the math kernel; `"eager"` is the safe fallback if errors occur.

### Cited Findings
- AMD's precision-support reference (ROCm 10.2.0) marks RDNA2 as ✅ for float16 and bfloat16 and ❌ for tf32 in general (compute-unit) ops. Its matrix-ops table also shows RDNA2 ✅ for fp16 and bf16 and ✅ int8. — [ROCm precision support](https://rocm.docs.amd.com/en/latest/reference/precision-support.html). One search-result summary of the same page described RDNA2 bf16 matrix ops as ❌, so I'm treating the bf16 matrix-acceleration row as uncertain.
- fp16 matmul and SDPA ran successfully on RX 6700 XT with `HSA_OVERRIDE_GFX_VERSION=10.3.0` and torch 2.14.1+rocm7.2. — [unsloth #17147](https://github.com/unslothai/unsloth/issues/17147)
- mDeBERTa under fp16 AMP: users report that the model "never gets updated", and that switching to bfloat16 fixed it at some speed cost — [PyTorch forums](https://discuss.pytorch.org/t/huggingface-microsoft-mdeberta-model-never-gets-updated-under-amp/155162). An HF forum post says "mdeberta does not support fp16 training yet… turn off fp16" — [HF forum](https://discuss.huggingface.co/t/metrics-of-of-mdeberta-v3-base-training-stuck-on-same-level/32288). A 2026 paper reports fp16 DeBERTa-v3 fine-tuning hitting NaN loss in early steps because of overflow in the disentangled attention — [arXiv 2607.20447](https://arxiv.org/pdf/2607.20447). Instability is also reported for deberta-v3-small — [HF forum](https://discuss.huggingface.co/t/numerical-instability-when-finetuning-deberta-v3-small/174444).
- AOTriton (PyTorch's ROCm flash/efficient SDPA backend) currently ships kernels for MI350 (gfx950) and RDNA4 (gfx1201). RDNA2 isn't mentioned. — [PyTorch blog on FlyDSL/AOTriton](https://pytorch.org/blog/accelerating-pytorch-on-amd-gpus-with-flydsl/). AMD calls the PyTorch math kernel the implicit fallback, and says SDPA is auto-detected only on a "supported arch + PyTorch ≥ 2.7 + AOTriton present". — [ROCm blog: attention backends](https://rocm.blogs.amd.com/software-tools-optimization/comfyui-fa-backends/README.html)

### Inferences
- XLM-R, MARBERT and DziriBERT (BERT/RoBERTa-style) can use `fp16=True`. The HF Trainer uses torch.amp with a GradScaler, which is the usual stable path for these models.
- mDeBERTa-v3-base: try `bf16=True` and check that the loss decreases. If bf16 is too slow on RDNA2 (likely, given no hardware bf16 acceleration), use fp32 with a smaller batch and gradient accumulation.
- `attn_implementation="sdpa"` is fine. On RDNA2 it will most likely take the math path, so it gives no flash-attention memory savings and attention memory still grows with seq_len². At max_len 128/256 that is small. DeBERTa has a custom disentangled attention and doesn't use SDPA anyway.
- Set `ROCBLAS_USE_HIPBLASLT=0` if hipBLASLt errors appear. hipBLASLt targets mostly newer archs, and the setting forces plain rocBLAS GEMMs.

### Gaps
- I found no benchmark of bf16 vs fp16 throughput on gfx103x.
- I couldn't confirm which SDPA backend is chosen on gfx1031+override. To check, run with `torch.nn.attention.sdpa_kernel(SDPBackend.FLASH_ATTENTION)` and watch for the rejection warning.

## 3. Memory budget in 12 GB (base vs large encoders; fp16, grad checkpointing, accumulation, 8-bit Adam)

### Takeaway
Every base-size model (110–280M params) fits easily for full fine-tuning at max_len 128/256 with batch 16–32 under AMP. XLM-R large (560M) with standard AdamW is tight but feasible at len 128 with a small micro-batch plus gradient checkpointing. It becomes comfortable with bitsandbytes 8-bit AdamW. bitsandbytes now officially supports ROCm, and its newer wheels (ROCm 7.14 / 10.0 builds) include gfx1031 natively.

### Cited Findings
- bitsandbytes says "All features are supported for both consumer RDNA devices and Data Center CDNA products." The PyPI Linux wheels built for ROCm 6.4.4/7.0.2/7.1.1/7.2.4 target RDNA gfx1030 (not 1031). The wheels for **ROCm 7.14.0 and 10.0.0 include gfx1030, gfx1031, gfx1032…**. Install with `pip install bitsandbytes`, which requires PyTorch ≥ 2.6. — [bitsandbytes installation docs](https://huggingface.co/docs/bitsandbytes/main/en/installation)
- AMD has published an 8-bit training/inference guide using bitsandbytes on AMD GPUs. — [ROCm blog: bnb 8-bit](https://rocm.blogs.amd.com/artificial-intelligence/bnb-8bit/README.html)
- The RX 6700 XT has 12 GB of VRAM and 384 GB/s of bandwidth. — [ApX hardware page](https://apxml.com/hardware/amd-rx-6700xt-12gb)

### Inferences
These are back-of-envelope estimates, not measured. Full fine-tuning with AdamW under AMP keeps fp32 weights (4 B), fp32 grads (4 B) and two Adam moments (8 B), about **16 bytes/param**, plus activations and about 0.5–1 GB of runtime/allocator overhead. With 8-bit Adam the moments take about 2 B, so about **10 bytes/param**.

| Model | Params (approx.) | Static state, AdamW / 8-bit Adam | Suggested config in 12 GB |
|---|---|---|---|
| DziriBERT (BERT-base) | ~124M | ~2.0 GB / ~1.2 GB | len 128: bs 32–64; len 256: bs 32 |
| MARBERT (BERT-base, 100k vocab) | ~163M | ~2.6 GB / ~1.6 GB | len 128: bs 32–64; len 256: bs 16–32 |
| XLM-R base (250k vocab) | ~278M | ~4.5 GB / ~2.8 GB | len 128: bs 32; len 256: bs 16 |
| mDeBERTa-v3-base (bf16/fp32) | ~278M (~86M backbone + ~190M embeddings) | ~4.5 GB / ~2.8 GB | fp32 len 128: bs 16; len 256: bs 8 + grad-accum. Disentangled attention uses more activation memory |
| XLM-R large | ~560M | ~9 GB / ~5.6 GB | AdamW: len 128, bs 4–8 + gradient checkpointing + accumulation (tight). 8-bit AdamW: len 128 bs 16, len 256 bs 8 |

- Most of the parameters in the multilingual models are in the embedding matrix. Freezing embeddings, or using 8-bit Adam (`optim="adamw_bnb_8bit"` in TrainingArguments), saves the most memory.
- Gradient checkpointing (`gradient_checkpointing=True`) costs roughly 20–30% speed and mainly matters for XLM-R large at len 256.
- To reduce fragmentation OOMs, set `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` or `garbage_collection_threshold:0.8,max_split_size_mb:512`. On ROCm builds `PYTORCH_CUDA_ALLOC_CONF` is also honoured; I couldn't fetch the 2.15 HIP notes page to confirm the exact precedence.

### Gaps
- I found no measured VRAM figures for these exact models on RDNA2.
- I couldn't confirm whether bnb's 8-bit optimizer kernels have been tested on gfx1031 rather than only built for it.

## 4. Expected throughput: local RX 6750 XT vs Kaggle/Colab T4/P100

### Takeaway
I found no published benchmark for BERT-class fine-tuning on an RX 6700/6750 XT versus T4/P100. Based on specs, an RX 6750 XT should be in the same class as a T4 for fp16 BERT-base fine-tuning, perhaps somewhat faster, because it has more memory bandwidth and no thermal throttling. A ~4,400-example dataset is tiny either way: an epoch of a base model at len 128 should take minutes. Local wins on iteration speed and on having no session limits.

### Cited Findings
- AMD's official PyTorch training benchmarks cover only Instinct MI300X/MI325X and state that other configurations aren't validated. — [ROCm PyTorch training docs](https://rocm.docs.amd.com/en/docs-6.4.2/how-to/rocm-for-ai/training/benchmark-docker/pytorch-training.html)
- RX 6700 XT: 12 GB, 384 GB/s. — [ApX](https://apxml.com/hardware/amd-rx-6700xt-12gb)

### Inferences
- From known public specs (not sourced in this session): T4 is ~65 TFLOPS fp16 with tensor cores, 320 GB/s and 16 GB, but often clocks down. P100 is ~19 TFLOPS fp16, 732 GB/s, 16 GB, with no tensor cores. RX 6750 XT is ~26 TFLOPS fp16 (packed math, no matrix cores) and 432 GB/s.
- Encoder fine-tuning at short sequence lengths is partly bandwidth- and overhead-bound, so all three cards should land within about 2× of each other.
- Rough expectation, to be verified with a 50-step timing run:
  - BERT/XLM-R-base, fp16, len 128: on the order of 50–150 samples/s. About 4,400 examples would take ~0.5–1.5 min per epoch.
  - XLM-R large: about 3× slower.
  - mDeBERTa in fp32: about 2× slower than fp16 models.
- The first epoch will be slower because of kernel JIT and tuning.
- Decision rule: local for base models and hyperparameter sweeps. Use Kaggle (P100/T4×2, 16 GB) only if XLM-R large at len 256 OOMs locally, or for 5-seed × many-model sweeps.

### Gaps
- I found no measured samples/sec for any RDNA2 card on HF Trainer encoder fine-tuning, and no T4 numbers in this session. Recommend a micro-benchmark on the actual machine.

## 5. Known pitfalls and workarounds

### Takeaway
The main failure modes are:
- a segfault on the first GPU op without the override;
- noisy hipBLASLt errors;
- mDeBERTa fp16 NaNs;
- first-run kernel compile and tuning delays;
- missing render/video groups;
- AMD's apparently shrinking RDNA2 support, so pin known-good versions.

### Cited Findings
- Segfault (exit 139) on the first op when the torch arch list lacks gfx1031. Fix: `HSA_OVERRIDE_GFX_VERSION=10.3.0`. hipBLASLt error spam is fixed with `ROCBLAS_USE_HIPBLASLT=0`. — [unsloth #17147](https://github.com/unslothai/unsloth/issues/17147)
- Missing groups or device nodes: `usermod -a -G render,video`, then check `/dev/kfd` and `rocminfo`. — [InsiderLLM](https://insiderllm.com/guides/rocm-not-detecting-gpu-amd-fix/)
- MIOpen find modes: NORMAL(1), FAST(2), HYBRID(3), DYNAMIC_HYBRID(5), TRUST_VERIFY(6/7). FAST uses the FindDb or falls back to immediate mode, giving a fast start with possibly slower kernels. The page states the default inconsistently (HYBRID vs DYNAMIC_HYBRID). — [MIOpen find & immediate mode](https://rocm.docs.amd.com/projects/MIOpen/en/latest/how-to/find-and-immediate.html)
- mDeBERTa-v3 fp16 overflow/NaN: use bf16 or fp32. — [PyTorch forum](https://discuss.pytorch.org/t/huggingface-microsoft-mdeberta-model-never-gets-updated-under-amp/155162); [arXiv 2607.20447](https://arxiv.org/pdf/2607.20447)
- AMD put Radeon 5000/6000 graphics drivers into "maintenance mode" (Oct 2025). That concerns graphics drivers, not ROCm, but it signals that RDNA2 is being de-prioritised. — [PCWorld](https://www.pcworld.com/article/2958799/radeon-6000-gpus-were-brand-new-3-years-ago-amds-already-dropping-support.html)

### Inferences
- MIOpen mainly affects convolutions. Transformer encoders spend most of their time in rocBLAS/hipBLASLt GEMMs, so MIOpen delays should be small. If needed, set `MIOPEN_FIND_MODE=FAST` and a persistent `MIOPEN_USER_DB_PATH` / `MIOPEN_CUSTOM_CACHE_DIR` (these variable names come from general MIOpen knowledge and weren't confirmed on the fetched page).
- Suggested `.envrc` / shell profile:

  ```bash
  export HSA_OVERRIDE_GFX_VERSION=10.3.0
  export ROCBLAS_USE_HIPBLASLT=0           # only if rocblaslt errors appear
  export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
  export MIOPEN_FIND_MODE=FAST             # optional
  export TOKENIZERS_PARALLELISM=false
  ```

- If an iGPU is present (for example a Ryzen 7000 APU), set `HIP_VISIBLE_DEVICES=0` (or `ROCR_VISIBLE_DEVICES`). With mixed GPUs the override applies to all of them, and unsloth warns about mixed-GPU hosts ([#17147](https://github.com/unslothai/unsloth/issues/17147)).
- Pin exact torch and ROCm versions in `uv.lock` once a working combination is found. Newer AMD wheel streams may drop the gfx1030 extra.
- Expect the desktop compositor to share the 12 GB. Leave about 0.5–1 GB of headroom, or run headless.

### Gaps
- I couldn't fetch the PyTorch 2.15 HIP semantics notes (only a redirect came back), so allocator env var precedence on ROCm wasn't confirmed.
- I found no 2026 Reddit/r/ROCm threads on gfx1031 encoder fine-tuning specifically.
