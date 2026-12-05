# Multilingual review sentiment: ensemble encoders, then tune neutral

## Summary

The best approach for this task is a K-fold ensemble of fine-tuned pretrained encoders, followed by per-class logit biases tuned on out-of-fold (OOF) predictions. Every recent shared task on Arabic, Maghrebi or code-mixed sentiment was won this way. On small 3-class sets, winning scores fall between about **0.65 and 0.81 F1**, and the top five teams are usually within 1 to 3 points of each other.

**Our data is mainly French, not Darija.** I measured the 3,849 reviews scraped so far (5 Dec, 05:09):

| Measure | Share of reviews |
|---|---|
| Latin script only | **86.5%** |
| …of which show French markers (le/la/très/service/…) | ~86% |
| …of which show English markers | ~15% |
| Arabic script only (MSA or Darija) | 11.4% |
| Mixed Arabic + Latin script | 2.1% |
| Contains Arabizi digits (3/7/9 inside words) | ~7% |

The marker counts come from a rough keyword heuristic, so read them as approximate. The conclusion is still clear. The backbone has to be strong on **French first**, then English, and cover the Arabic-script and Arabizi rows as a secondary target. This puts the multilingual encoders ahead of the Algerian-only ones. **XLM-T** (`cardiffnlp/twitter-xlm-roberta-base[-sentiment]`) is the main model, and **DziriBERT** is the ensemble member that covers Arabic-script, Darija and Arabizi rows.

Measured so far: the TF-IDF char n-gram + logistic regression baseline scores **macro-F1 0.727 ± 0.019** in 5-fold CV. Per class: positive 0.91, negative 0.82, **neutral 0.45**. The label split is 61% positive, 28% negative and 11% neutral. Neutral is where the remaining macro-F1 is.

The most valuable levers:

- Train with plain or mildly weighted cross-entropy for 6 to 8 epochs at LR around 2e-5.
- Average 5 folds and several seeds.
- Blend in the char-n-gram TF-IDF model.
- Tune per-class logit biases on OOF predictions to maximise macro-F1.

Locally, the RX 6750 XT (gfx1031) can fine-tune every base-size candidate once `HSA_OVERRIDE_GFX_VERSION=10.3.0` is exported. Without the override the first GPU operation segfaults. On this machine `/dev/kfd` and `/dev/dri/renderD128` are already world-readable and writable, so **no `render` group change or re-login is needed**.

## Winning pattern: fine-tuned encoders plus K-fold averaging

Across six relevant shared tasks, the same pattern wins. Teams fine-tune an encoder pretrained on a matching language and social-media register, then average its logits across folds, seeds or backbones.

- **AHaSIS 2025** (3-class hotel-review sentiment, Saudi and Moroccan Darija, 860 training items) is the closest task in format. **iWAN-NLP won with 0.81** using MARBERTv2, SaudiBERT and DarijaBERT, each trained with stratified 5-fold CV and averaged across folds and models. They also used label smoothing, warmup, mixed precision and early stopping. Second place (0.79) used a single AraBERTv02 with frozen lower layers and class weighting. GPT-4o few-shot reached only 0.76, and SetFit 0.73 ([AHaSIS overview](https://arxiv.org/html/2511.13335v1)).
- **SemEval-2023 AfriSenti, Algerian track (arq)** had 1,652 training tweets. **NLP-LISAC won with 74.20 weighted F1** using plain DziriBERT (batch 8, 4 epochs, LR 5e-5, no ensemble). The overall AfriSenti winner, NLNDE, added **task-adaptive pretraining**: continued masked-LM training on the task's own text before fine-tuning. That trick uses no external data and is allowed here ([AfriSenti overview](https://arxiv.org/pdf/2304.06845); [NLP-LISAC](https://aclanthology.org/2023.semeval-1.28.pdf)).
- **SemEval-2020 SentiMix** is code-mixed English with Hindi or Spanish. XLM-R-based systems and ensembles beat the mBERT baseline by about 10 points. Hinglish was won at 75.0 with XLM-R plus adversarial training ([SentiMix overview](https://ar5iv.labs.arxiv.org/html/2008.04277)). The language pair differs, but this is the closest evidence that multilingual encoders handle Latin-script code-switching.

The neutral class drives the gap between headline scores and macro-F1. In WANLP 2021 ArSarcasm-v2, the winner scored 0.748 on positive/negative F1 but just **0.6625 on 3-class macro-F1** ([WANLP 2021](https://aclanthology.org/2021.wanlp-1.36.pdf)). In NADI 2022 a plain MARBERT fine-tune scored 72.36 and the winning ensemble 75.16, so a strong baseline leaves little room ([NADI 2022](https://ar5iv.labs.arxiv.org/html/2210.09582)). On Zindi TUNIZI (Tunisian Arabizi), the 2nd-place solution stacked 5-fold OOF predictions. Its members were close: arabertv02 0.809, bert-base 0.805, fastText+LightGBM 0.802, **TF-IDF+NB 0.795**. The team submitted a 0.804 entry when another candidate scored 0.842, so choosing the submission can cost more than choosing the model ([ktrw1011](https://github.com/ktrw1011/sentiment-analysis-for-tunisian-arabizi); [Zindi discussion](https://zindi.world/competitions/ai4d-icompass-social-media-sentiment-analysis-for-tunisian-arabizi/discussions/6495)).

Many winners also used tricks that are **forbidden here**: continued pretraining on web corpora, MT or dictionary augmentation, external lexicons, extra labelled corpora, and LLM prompting. What remains is still the core recipe: pretrained backbones, K-fold logit averaging, light class weighting, task-adaptive MLM on archive and test text, and stacking with a char-n-gram model. No sourced write-up documents per-class bias tuning for macro-F1 in these tasks. The recommendation rests on the logit-adjustment literature and standard Kaggle practice.

## Model choice for French-heavy, code-switched text

Model choice comes down to tokenizer fit and pretraining domain more than parameter count. The reference benchmarks are the DziriBERT paper's 10-seed results ([DziriBERT paper](https://arxiv.org/abs/2109.12346)) and the AfriSenti arq/ary tracks ([AfriSenti paper](https://arxiv.org/abs/2302.08956)):

| Model | Twifil (Algerian, mostly Arabic script) macro-F1 | Narabizi (Algerian Arabizi) macro-F1 | AfriSenti arq / ary | Covers French / English |
|---|---|---|---|---|
| XLM-T (XLM-R + 198M tweets) | – | – | **69.5** / 58.3 | **Yes** |
| XLM-R base (278M) | 79.5 | **32.2** | 65.9 / 50.9 | Yes |
| XLM-R large (560M) | – | – | 63.9 / 57.7 | Yes |
| DziriBERT (124M) | **80.0** | **61.2** | – | Partly (Algerian tweets include French) |
| MARBERT (163M) | 79.9 | 55.5 | – | No (Arabic only) |
| mBERT | 73.8 | 49.3 | – | Yes |

Ranking for our mix, 86% French or English Latin script and about 14% Arabic script or Arabizi:

1. **`cardiffnlp/twitter-xlm-roberta-base-sentiment`** (or `-base`). It covers French and English natively and has a social-media register. It was the best model of 270M parameters or fewer on AfriSenti arq, and the `-sentiment` variant already has a negative/neutral/positive head trained on Arabic, French and English tweets ([model card](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment)). Use LR ≤ 2e-5, because XLM-R becomes unstable at higher learning rates on small data ([Krajanowski thesis](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf)).
2. **`alger-ia/dziribert`**. It is the strongest model on the Arabic-script and Arabizi minority: it beats XLM-R by about 29 points on Narabizi. Its Algerian tweet pretraining includes some French. It is a diversity member, valuable even if its overall OOF score is lower.
3. **A French-specialised or newer multilingual encoder as a third member.** The research did not benchmark these on our task, so treat them as untested candidates to check on OOF, not as recommendations backed by numbers. Options: `algerian-nlp/DZAIR` (2026, Algerian with explicit French code-switching and about 12% Arabizi; authors' own numbers only, 59.6 vs DziriBERT 56.6 on Narabizi ([card](https://huggingface.co/algerian-nlp/DZAIR))), `jhu-clsp/mmBERT-base` (307M, no Maghrebi results yet), or a French model such as CamemBERT (not covered by this research).
4. **`UBC-NLP/MARBERTv2`** is now lower priority. It is strong on MSA and Arabic-script dialect (80.83 on ORCA sentiment ([ORCA](https://arxiv.org/abs/2212.10758))), but it is Arabic-only and would see about 86% of our rows as out-of-vocabulary Latin text.

Larger models are not worth it here: XLM-R large did not beat base on arq. **Avoid mDeBERTa-v3**. Its fp16 overflow causes NaN losses, and bf16 is slow on RDNA2.

This ranking is still an extrapolation. No benchmark contains French-dominant restaurant reviews code-switched with Darija and MSA. The first 5-fold runs settle it, and blend weights should follow the measured OOF results.

## Imbalance and small-data training

**Neutral is the minority class (11%) and the weakest (F1 0.45 on the baseline).** For a 3-class problem with this imbalance, the evidence favours simple training plus post-hoc correction over focal loss:

- Focal loss was designed for object detection with imbalance around 1:1000 ([Lin et al.](https://arxiv.org/pdf/1708.02002)). A 2025 controlled BERT study found **plain CE gave the best balance**, and argued that reweighting or focal loss can amplify label noise and hurt macro-F1. It used one dataset and one seed, so it is weak evidence ([arXiv 2510.10025](https://arxiv.org/html/2510.10025v2)).
- **Logit adjustment:** subtract τ·log(prior) from the logits, as in Menon et al. ([arXiv 2007.07314](https://arxiv.org/abs/2007.07314)), or better, tune the bias empirically on OOF predictions ([Prior2Posterior](https://arxiv.org/html/2412.16540v1)). Fix b_pos = 0, grid b_neg and b_neu over [-2, 2] in 0.05 steps, and take the centre of the macro-F1 plateau. With two parameters on about 4,400 OOF rows the overfitting risk is low. Don't combine heavy class weights with bias tuning. Expected gain is +1 to +3 macro-F1; that is my estimate, with no source measuring it for this setting.
- **Label noise on neutral:** in comparable Darija data, annotators agreed on it with κ = 0.22, and most disagreements were negative vs neutral ([Krajanowski thesis](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf)). Use label smoothing of 0.05 to 0.1. Use cleanlab on OOF probabilities to *inspect* or down-weight suspect rows, and never clean the validation folds ([Confident Learning](https://arxiv.org/abs/1911.00068v4)).

**Fine-tuning stability matters more than tricks at this data size:**
- Train longer than the 3-epoch default. Mosbach et al. used LR 2e-5, 10% warmup and 20 epochs, and cut CoLA seed std from 25.6 to 1.8 ([arXiv 2006.04884](https://arxiv.org/html/2006.04884v3)). At about 3,500 rows per fold and batch 32, use 6 to 8 epochs with evaluation every half epoch.
- Re-initialising the top 1 to 3 layers helps. LLRD and mixout gains are inconsistent ([Zhang et al.](https://arxiv.org/pdf/2006.05987)).
- **Average seeds; don't pick the best one.** Selecting the best of many seeds overfits validation (Zhang et al.).
- R-Drop gives about +1 point on GLUE at twice the compute ([arXiv 2106.14448](https://arxiv.org/pdf/2106.14448)). AWP and EMA/SWA show up in Kaggle NLP winners, without published ablations.

**Using test.csv within the rules:** task-adaptive MLM on archive plus test text is the safe option ([Gururangan et al.](https://arxiv.org/abs/2004.10964)). Pseudo-labelling can help, but confirmation bias is worst for the minority neutral class ([AAAI 21391](https://ojs.aaai.org/index.php/AAAI/article/view/21391/21140)). If you try it, do one round only: confidence above 0.9 for positive and negative and above 0.75 for neutral, capped at the training neutral ratio, soft labels with weight 0.3 to 0.5, never in validation folds.

**Normalisation:** keep it light and matched to each backbone.
- For French and English: lowercase, mask URLs, collapse three or more repeated characters to two, and keep accents (XLM-R's tokenizer handles them).
- For Arabic script: remove diacritics and tatweel.
- Keep emojis.
- **Never split the digits 3/7/9 off Latin letters** ("3ndi", "7lou"), because Arabizi models rely on those tokens staying whole.
- Arabizi-to-Arabic transliteration helped shallow classifiers in older work ([Guellil et al. 2018](https://aclanthology.org/W18-6249/)). With only about 7% Arabizi it is not worth the effort.

SetFit's advantage shrinks from +19 points at 8 examples per class to +5.6 at 64 ([SetFit paper](https://arxiv.org/pdf/2209.11055)). At more than 400 examples per class it is at most a diverse ensemble member.

## GPU: RX 6750 XT (gfx1031) on ROCm

The RX 6750 XT is still not officially supported. AMD lists RDNA2 only as **gfx1030**, and the wheels ship gfx1030 kernels ([AMD PyTorch install](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html)). A November 2026 report on an RX 6700 XT (gfx1031), using the same ROCm 7.2.4 installed here with torch+rocm7.2, segfaulted on the first GPU op. Setting **`HSA_OVERRIDE_GFX_VERSION=10.3.0`** fixed it, and fp16 matmul, SDPA and conv then ran. `ROCBLAS_USE_HIPBLASLT=0` silences harmless "rocblaslt error" lines ([unsloth #17147](https://github.com/unslothai/unsloth/issues/17147)).

On this machine:
- `rocminfo` already shows **gfx1031 / AMD Radeon RX 6750 XT** under ROCm 7.2.4.
- `/dev/kfd` and `/dev/dri/renderD128` have permissions `crw-rw-rw-`, so **no group change is needed**.
- For the Python 3.11 uv venv, install torch from `https://download.pytorch.org/whl/rocm7.2`. The wheel bundles its own ROCm userspace. Arch's `python-pytorch-rocm` targets the system Python and can't serve a 3.11 venv ([Arch package](https://archlinux.org/packages/extra/x86_64/python-pytorch-rocm/)).

Environment variables: `HSA_OVERRIDE_GFX_VERSION=10.3.0`, `ROCBLAS_USE_HIPBLASLT=0`, `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`, `TOKENIZERS_PARALLELISM=false`.

- **Precision:** use fp16 for the BERT and RoBERTa family (XLM-T, DziriBERT, MARBERTv2). bf16 has no matrix acceleration on RDNA2 ([ROCm precision support](https://rocm.docs.amd.com/en/latest/reference/precision-support.html)).
- **Attention:** the fast SDPA kernels (AOTriton) target newer chips, so expect the math kernel. That costs little at max_len 128 ([PyTorch blog](https://pytorch.org/blog/accelerating-pytorch-on-amd-gpus-with-flydsl/)).
- **Memory:** base models take about 2 to 4.5 GB of training state, so batch 32 at length 128 fits in 12 GB.
- **Speed:** there are no measured RDNA2 figures. My estimate from specs is about 0.5 to 1.5 minutes per epoch for 4,400 short reviews. Confirm it with a 50-step timing run.
- **8-bit Adam:** bitsandbytes' ROCm wheels include gfx1031 if a large model is ever needed ([bitsandbytes docs](https://huggingface.co/docs/bitsandbytes/main/en/installation)).

## Recommended plan, in priority order

Every model uses the same **stratified 5-fold split** with a fixed seed. Stratify on label crossed with script bucket (Latin / Arabic / mixed). Dedupe on normalised text and group duplicates so copies never land on both sides of a fold. All selection happens on OOF macro-F1. Never tune on the public leaderboard.

| Priority | Step | Concrete settings | Why |
|---|---|---|---|
| 1 | Folds + TF-IDF baseline (**done: 0.727**) | char_wb 2–5 + word 1–2 TF-IDF, logistic regression, OOF and test probabilities saved | Gives a floor and a stacking member |
| 2 | GPU check | torch from the rocm7.2 index; env vars above; fp16 matmul smoke test; 50-step timing run | Confirms the override works before long runs |
| 3 | **XLM-T 5-fold** | max_len 128, bs 32, LR 1.5–2e-5, AdamW wd 0.01, 10% warmup + linear decay, 6–8 epochs, eval every ½ epoch, keep best by fold macro-F1, label smoothing 0.05, plain CE, fp16 | Main model: French and English plus some Arabic |
| 4 | **DziriBERT 5-fold** | Same recipe, LR 2e-5 | Covers Arabic-script and Arabizi rows |
| 5 | Blend + bias tuning → **safe submission** | Average probabilities across folds; blend weights by optimising OOF log-loss; grid b_neg, b_neu; verify with nested folds | Locks in a strong, defensible submission |
| 6 | Task-adaptive MLM on XLM-T, then re-run 5-fold | MLM on archive + test text, 2–3 epochs, LR 5e-5, 15% masking | AfriSenti winner's in-rules trick |
| 7 | Extra seeds for the best 2 backbones | +1–2 seeds × 5 folds; optionally EMA (0.999) or R-Drop α=1 | Averaging cuts seed variance |
| 8 | Optional third backbone | DZAIR, mmBERT-base, a French encoder or MARBERTv2; keep only if the OOF blend improves by ≥ 0.5 | Untested on this data |
| 9 | Final stack + bias + cleanlab check | Multinomial LR stacker (C 0.1–1) on OOF probabilities, or weighted average; re-tune bias; inspect top cleanlab flags | Final macro-F1 calibration |
| 10 | Submission selection | Submit the safe blend from step 5 and the best nested-CV blend; prefer the one with more stable fold-wise macro-F1 | The TUNIZI 0.804-vs-0.842 lesson |

**Fallbacks:**
- If the GPU override still segfaults, try AMD's `stable.repo.amd.com/rocm/whl-next` index with `torch[device-gfx1030]==2.13.0+rocm10.0.0`.
- If that also fails, run XLM-T 5-fold on CPU at max_len 64 (slow, several hours) and blend it with TF-IDF.
- **If the mentor rules out pretrained checkpoints,** the plan reduces to the TF-IDF ensemble, word + char variants, possibly fastText trained from scratch, plus OOF bias tuning. Expect a much lower ceiling: on imbalanced Moroccan Arabizi, TF-IDF trailed the best encoder by about 9 macro-F1 points.

## Conclusion

Data and tokenizer fit matter more than architecture here. Because our reviews are about 86% French or English in Latin script, a multilingual tweet-trained encoder (XLM-T) should lead. An Algerian model (DziriBERT) is valuable as the member that covers the roughly 14% of Arabic-script and Arabizi rows. Once two or three diverse backbones are averaged across folds, the remaining gains come from calibration, not capacity. Most of the uncertainty sits in the neutral class (baseline F1 0.45), and two cheap, in-rules steps target it directly: an OOF-tuned bias and light label smoothing.

The main unknown is mentor approval of pretrained checkpoints. If they are ruled out, the expected ceiling drops more than any technique here can recover, so get that answer first.
