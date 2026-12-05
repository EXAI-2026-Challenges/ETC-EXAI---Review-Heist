# Pretrained models to beat XLM-T on French-dominant, code-mixed restaurant-review sentiment (3-class, macro-F1)

Context: ~4,400 labeled reviews; about 86% French, 15% containing English, 11% Arabic script and 7% Arabizi; 11% neutral. Current holdout macro-F1: TF-IDF LR 0.715, cardiffnlp/twitter-xlm-roberta-base-sentiment 0.743, alger-ia/dziribert 0.724. Hardware: RX 6750 XT (gfx1031), 12 GB, ROCm 7.2, fp16 OK, no flash-attention.

Research budget note: about 15 tool calls. Several exact numbers (EuroBERT French per-language scores, XLM-T French macro-F1, BGE-M3/Qwen3-Embedding French MTEB scores) could not be retrieved and are listed under Gaps.

## 1. French encoders (CamemBERT family, FlauBERT, ModernCamemBERT, sentiment-pretrained checkpoints)

### Takeaway
`almanach/camembertav2-base` (DeBERTaV3-style, about 0.1B on the card, released Nov 2024) is the strongest published French base encoder for classification. It scores 95.63 on FLUE-CLS (Amazon reviews, binary) against 94.62 for the original CamemBERT, and 84.82 on French XNLI against 81.95. ModernCamemBERT (2025) is faster but slightly worse on classification. No published French restaurant, Google Maps or TripAdvisor benchmark was found.

### Cited Findings
- **Fine-tuning results on the CamemBERTav2 card:**

  | Task | CamemBERT | CamemBERTa | CamemBERTv2 | CamemBERTav2 |
  |---|---|---|---|---|
  | CLS (FLUE) | 94.62 | 94.92 | 95.07 | **95.63** |
  | PAWS-X | 91.36 | 91.67 | 92.00 | **93.06** |
  | XNLI | 81.95 | 82.00 | 81.75 | **84.82** |
  | FTB-NER | 89.97 | 90.33 | 91.99 | **93.40** |

  — [almanach/camembertav2-base](https://huggingface.co/almanach/camembertav2-base)
- **CamemBERT v2 tokenizer and context:** new WordPiece tokenizer, 32,768 tokens, needs the fast tokenizer, 1024-token context. The card lists 0.1B parameters. — [almanach/camembertav2-base](https://huggingface.co/almanach/camembertav2-base)
- **CamemBERT 2.0 pretraining:** about 275B tokens, mostly CulturaX (~265B), HALvesting (4.7B) and French Wikipedia (Apr 2024). The original CamemBERT used ~32B tokens. Architecture: 12 layers, 768 hidden. — [CamemBERT 2.0 paper, arXiv 2411.08868](https://arxiv.org/html/2411.08868v1)
- **CLS fine-tuning recipe in the paper (Table 7):** LR searched over {3, 5, 7}e-5, 6 epochs, batch size {32, 64}, no warmup, max length 1024. The paper compares only against base French models, not XLM-R or large models. — [arXiv 2411.08868](https://arxiv.org/html/2411.08868v1)
- **Official CLS fine-tune:** `almanach/camembertv2-base-cls` reports 0.952 accuracy on FLUE-CLS. — [model card](https://huggingface.co/almanach/camembertv2-base-cls)
- **ModernCamemBERT** (`almanach/moderncamembert-base` and `almanach/moderncamembert-cv2-base`, 0.1B, 8192 context, MIT license):

  | Model | CLS | PAWS-X | XNLI |
  |---|---|---|---|
  | ModernCamemBERT | 94.92 | 92.52 | 83.62 |
  | ModernCamemBERT-CV2 | 94.86 | 92.71 | 82.85 |
  | CamemBERTav2 | 95.63 | 93.06 | 84.82 |

  — [almanach/moderncamembert-base](https://huggingface.co/almanach/moderncamembert-base)
- **ModernBERT vs DeBERTaV3:** the authors conclude that the older architecture "remains superior in sample efficiency and overall benchmark performance". ModernBERT's main advantage is training and inference speed. — [arXiv 2504.08716](https://arxiv.org/html/2504.08716v2)
- **CamemBERT-large vs XLM-R-large on French XNLI:** 85.7 vs 85.2. This is an older 2019/2020 source, the CamemBERT paper; the snippet table was hard to read, so verify. — [CamemBERT paper, arXiv 1911.03894](https://arxiv.org/pdf/1911.03894)
- **`cmarkea/distilcamembert-base-sentiment`** (2022, CAp): trained on about 205k Amazon-fr and 236k Allociné reviews, 5 star classes.
  - 5-class: 61.01% exact and 88.80% top-2 accuracy, vs 54.41% and 82.82% for `nlptown/bert-base-multilingual-uncased-sentiment`.
  - Binary: 97.52%, vs 95.69% for `tblard/tf-allocine` and 94.29% for barthez-sentiment.

  — [model card](https://huggingface.co/cmarkea/distilcamembert-base-sentiment)
- **`tblard/tf-allocine`** (TensorFlow CamemBERT-base, older, around 2020): 97.44% test accuracy on binary Allociné. — [model card](https://huggingface.co/tblard/tf-allocine)

### Inferences
- CamemBERTav2 should be the best French-only base candidate. Its 32k French WordPiece vocabulary will likely handle Arabic-script reviews poorly (mostly [UNK] or fragmented), which is about 11% of the data. It is therefore best used as an ensemble member alongside a multilingual model, or with Arabic rows routed elsewhere.
- DeBERTaV3-family models have known fp16 overflow and instability issues in some setups (general community knowledge, not verified for v2). Watch for NaN loss and fall back to fp32 for the head or a lower LR.
- **Warm-start option:** `cmarkea/distilcamembert-base-sentiment` (5-star reviews, very close domain) could be fine-tuned with a re-initialized 3-class head, or have its star logits mapped to classes. Its "3 stars = neutral" supervision is relevant to the hard neutral class. It is only DistilCamemBERT (68M), so it is more useful as an ensemble member than as the top model.
- `nlptown/bert-base-multilingual-uncased-sentiment` and `tblard/tf-allocine` are older (2020) and dominated by the above. Low priority.

### Gaps
- No FlauBERT base/large FLUE-CLS numbers were retrieved in this pass. FlauBERT is 2019/2020, and the FlauBERT paper is arXiv 1912.05372.
- No direct Allociné or MARC-fr comparisons of CamemBERTav2 vs XLM-R-large were found.
- No published French restaurant, Google Maps or TripAdvisor sentiment benchmark was found.
- No 2025-2026 French ModernBERT-style encoder other than ModernCamemBERT was found. `rntc/cpt-fr-base` appeared in search results but was not examined.

## 2. Multilingual encoders that beat XLM-R base

### Takeaway
`jhu-clsp/mmBERT-base` (Sep 2025, 307M total parameters, about 110M non-embedding) beats XLM-R base on XNLI: 77.1 vs 74.6 averaged over XTREME. On French it scores 80.2 on XNLI and 92.0 on PAWS-X, against 75.9 and 90.0 for EuroBERT-210m. On French, XLM-R-large (560M) remains the strongest classical multilingual option, at about 85.2 on French XNLI (older source). Embedding models score low on MTEB AmazonReviews-fr (about 0.41-0.44 accuracy, 5-class linear probe), so they are ensemble add-ons rather than replacements.

### Cited Findings
- **mmBERT paper, XTREME XNLI average:**

  | Model | XNLI |
  |---|---|
  | mDistilBERT | 60.8 |
  | Multilingual MiniLM | 71.2 |
  | mmBERT-small | 73.6 |
  | mGTE-base | 73.9 |
  | XLM-R base | 74.6 |
  | **mmBERT-base** | **77.1** |

  — [mmBERT, arXiv 2509.06888](https://arxiv.org/html/2509.06888v1)
- **mmBERT paper, French specifically:**

  | Model | XNLI-fr | PAWS-X-fr |
  |---|---|---|
  | EuroBERT-210m | 75.9 | 90.0 |
  | mmBERT-small | 79.0 | 90.6 |
  | mmBERT-base | 80.2 | 92.0 |

  On the average over EuroBERT's languages: XNLI 71.9 / 75.8 / 77.7 and PAWS-X 86.7 / 88.3 / 89.0, in the same order. — [arXiv 2509.06888](https://arxiv.org/html/2509.06888v1)
- **mmBERT sizes:** mmBERT-base is 307M total (~110M non-embedding); mmBERT-small is 140M (42M non-embedding). Pretrained on 3T tokens in 1800+ languages. — [arXiv 2509.06888](https://arxiv.org/html/2509.06888v1), [HF blog](https://huggingface.co/blog/mmbert)
- **mmBERT NLU fine-tuning sweep:** LR in {2e-5 … 8e-5}, epochs in {1, 2, 3, 5, 10}, batch 32, warmup ratio 0.06. Most models peaked at 2e-5 or 3e-5. — [arXiv 2509.06888](https://arxiv.org/html/2509.06888v1)
- **MTEB v2 classification averages from the mmBERT paper:**
  - Multilingual: XLM-R base 54.5, mmBERT-base 53.6, mGTE-base 53.1.
  - English: mmBERT-base 64.8, XLM-R base 63.9.
  - These are frozen-embedding results, so the gap to fine-tuning differs.
  - mDeBERTa scored 42.5 multilingual MTEB average as a raw encoder.

  — [arXiv 2509.06888](https://arxiv.org/html/2509.06888v1)
- **A third-party 2026 paper (MrBERT)** reports mmBERT at a 77.76 average vs 75.42 for xlm-roberta-base on its multilingual benchmark. — [MrBERT, arXiv 2602.21379](https://arxiv.org/pdf/2602.21379)
- **mDeBERTa-v3-base vs XLM-R-base:** 79.8 vs 76.2 on cross-lingual XNLI (zero-shot transfer, 2021 source). — [DeBERTaV3, arXiv 2111.09543](https://arxiv.org/pdf/2111.09543)
- **A 2026 multilingual tweet emotion study** found mDeBERTa-v3 (.838), XLM-R-base (.840) and Twitter-XLM-R (.840) essentially tied in micro-F1. — [arXiv 2604.12633](https://arxiv.org/pdf/2604.12633)
- **EuroBERT** (`EuroBERT/EuroBERT-210m`, `EuroBERT/EuroBERT-610m`, Mar 2025): the card claims the 610m model is competitive with XLM-R-XL on most multilingual tasks. Recommended XNLI LR is 3.6e-5. — [EuroBERT-610m card](https://huggingface.co/EuroBERT/EuroBERT-610m), [paper arXiv 2503.05500](https://arxiv.org/pdf/2503.05500)
- **French MTEB, AmazonReviewsClassification (fr) accuracy (2024):**

  | Model | AmazonReviews-fr | MassiveIntent-fr |
  |---|---|---|
  | multilingual-e5-base | 0.41 | 0.61 |
  | multilingual-e5-large | 0.42 | 0.64 |
  | e5-mistral-7b-instruct | 0.37 | 0.46 |
  | sentence-camembert-large | 0.38 | 0.63 |
  | LaBSE | 0.39 | 0.60 |
  | OpenAI ada-002 | 0.44 | 0.65 |

  — [MTEB-French, arXiv 2405.20468](https://arxiv.org/html/2405.20468v1)

### Inferences
- **mmBERT-base on French:** likely beats XLM-R-base / XLM-T by a few points (+5.6 French XNLI over EuroBERT-210m; +2.5 XTREME XNLI over XLM-R base). It covers Arabic script natively with a Gemma-2-style 256k vocabulary. Its ModernBERT architecture uses SDPA when flash-attention is absent, so it runs on ROCm, but unpadding speedups are lost.
- **XLM-R-large** (`FacebookAI/xlm-roberta-large`, 560M) is the safest "bigger multilingual" upgrade. It is known to be seed-unstable on small data (general knowledge), so run 3+ seeds with LR 1e-5 and warmup.
- **EuroBERT** has no Arabic in its pretraining focus (European plus some major languages) and scored below mmBERT on French XNLI. Lower priority.
- **Embedding plus LR is not competitive alone:** e5-large reaches about 42% on 5-class Amazon-fr as a frozen-feature probe. It may still add diversity to an ensemble.

### Gaps
- XLM-R-large and mDeBERTa French-specific XNLI numbers in the mmBERT paper were not in the retrieved content.
- No French AmazonReviews scores were found for BGE-M3, gte-multilingual-base, Jina v3, multilingual-e5-large-instruct or Qwen3-Embedding.
- twhin-bert was not researched.
- XLM-T French macro-F1 from the XLM-T paper could not be extracted (PDF unreadable).

## 3. Small decoder LLMs as LoRA classifiers; ROCm 4-bit; LLM embeddings

### Takeaway
A December 2025 study on small labeled sets (about 1.5k-1.7k training examples) found LoRA plus a classification head on Llama-3.2-3B roughly ties fine-tuned BERT-class encoders: slightly better on one dataset, slightly worse on the other. Inference was about 19× slower. bitsandbytes 4-bit is not validated on gfx1031, so plan fp16 LoRA. Models up to about 1.7B fit comfortably in 12 GB, and about 3-4B fits tightly.

### Cited Findings
- **arXiv 2512.12677 (Dec 2025) setup:** patent classification. Training sets were CLV 1,481 train / 5 labels and WIPO 1,731 train / 14 labels. LoRA r=8/16, α=16, dropout 0.05, LR 2e-4, QLoRA NF4, one 24 GB L4.
- **Its F1 results:**

  | Model | Approach | CLV F1 | WIPO F1 |
  |---|---|---|---|
  | Llama-3.2-3B | classification head | 0.860 | 0.785 |
  | Gemma-2-2B | classification head | 0.828 | 0.797 |
  | Phi-3-mini | classification head | 0.849 | 0.797 |
  | PatentBERT | encoder | 0.854 | 0.801 |
  | ModernBERT-base | encoder | 0.852 | 0.806 |
  | Mistral-7B | instruction tuning | 0.853 | 0.819 |

  Inference throughput: PatentBERT about 35.5 samples/s vs 1.88 for Llama-3.2-3B.

  — [arXiv 2512.12677](https://arxiv.org/html/2512.12677v1)
- **Qwen3 0.6B-8B with LoRA (multiple-choice tasks):** classification-head fine-tuning beats label generation by +2-3% at the 0.6B and 1.7B scales. — [arXiv 2607.03801](https://arxiv.org/pdf/2607.03801)
- **bitsandbytes on ROCm:** the ROCm/bitsandbytes README lists RDNA support only for gfx1100. The 0.50.0 release notes say the 4-bit GEMM was validated on gfx1100, gfx1201 and gfx1151. gfx1031 is not listed. — [ROCm/bitsandbytes](https://github.com/ROCm/bitsandbytes), [0.50.0 release](https://sourceforge.net/projects/bitsandbytes.mirror/files/0.50.0/)
- **A user report** shows an RX 6700 XT (gfx1031) on ROCm 6.2.4 with bitsandbytes issues and a community fork. — [bitsandbytes issue 1464](https://github.com/bitsandbytes-foundation/bitsandbytes/issues/1464)

### Inferences
- **VRAM estimates** (fp16 weights at 2 bytes/param, LoRA r=16, max_len 128, gradient checkpointing):

  | Model | Weights | Training total |
  |---|---|---|
  | Qwen3-0.6B / Qwen2.5-0.5B | ~1.2 GB | ~3-4 GB |
  | Qwen3-1.7B / Qwen2.5-1.5B | ~3.4 GB | ~6-7 GB at batch 8 |
  | Llama-3.2-3B / Qwen2.5-3B | ~6.4 GB | ~9-11 GB at batch 4 with grad accumulation (tight but feasible) |
  | Qwen3-4B / Gemma-3-4B | ~8 GB | likely OOM without 4-bit (avoid) |

  The math-SDPA fallback has memory quadratic in sequence length, so keep max_len at 128.
- **Use the fp16 caveat:** Gemma-family models are known to overflow in fp16 (they were trained in bf16), and bf16 is slow on this card. Prefer Qwen2.5/Qwen3 or Llama-3.2 for fp16 LoRA. This is general knowledge, not verified here.
- **Expected gain:** on 4.4k examples a 1.5-3B LoRA classifier will probably land near CamemBERTav2 or XLM-R-large rather than clearly above them. Its value is ensemble diversity and better multilingual and Arabizi coverage. Qwen2.5/3 have strong French and some Arabic.
- **LLM embeddings plus LR** (Qwen3-Embedding-0.6B, multilingual-e5-large-instruct) are cheap: one forward pass with no training. Given the MTEB-fr AmazonReviews accuracy of about 0.42 for e5-large, expect them below fine-tuned encoders alone. They are useful only as a stacking member.

### Gaps
- No French- or multilingual-sentiment-specific evidence was found comparing LoRA LLM classifiers vs CamemBERT or XLM-R.
- SmolLM3 and Ministral were not evaluated.
- Qwen3-Embedding French classification scores were not retrieved.

## 4. Ranked shortlist for this data and hardware

### Takeaway
In order of priority:
1. CamemBERTav2-base
2. XLM-R-large
3. mmBERT-base
4. Qwen2.5/Qwen3-1.5-1.7B LoRA classification head (fp16)
5. A cheap warm-start/embedding member: distilcamembert-sentiment or e5-large-instruct with LR

Then ensemble by averaging probabilities and tuning the decision threshold for neutral. Hyperparameters below are inferences from the cited recipes, adapted for 4.4k short texts.

### Cited Findings
- **Basis for CamemBERTav2 at #1:** best French CLS (95.63) and XNLI (84.82) among French base models. — [card](https://huggingface.co/almanach/camembertav2-base)
- **Basis for XLM-R-large at #2:** 85.2 on French XNLI vs 85.7 for CamemBERT-large (older source). — [arXiv 1911.03894](https://arxiv.org/pdf/1911.03894)
- **Basis for mmBERT-base at #3:** 80.2 XNLI-fr and 77.1 XTREME XNLI, vs 74.6 for XLM-R-base. — [arXiv 2509.06888](https://arxiv.org/html/2509.06888v1)
- **Basis for the LoRA LLM at #4:** Llama-3.2-3B classification head scored 0.860 vs 0.854 for BERT, with about 1.5k training examples. — [arXiv 2512.12677](https://arxiv.org/html/2512.12677v1)

### Inferences (recommended settings; VRAM estimates are inferred, fp16, no flash-attention)

| # | Model (HF ID) | Params | LR | Epochs | Batch | max_len | Est. VRAM | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | `almanach/camembertav2-base` | ~0.1B (card), ~112M est. | 3e-5 (sweep 2e-5 to 5e-5), warmup 0.06-0.1 | 6-10 | 16-32 | 128-192 | ~3-5 GB | French SOTA base. Weak on Arabic script, so ensemble with a multilingual model. Watch DeBERTa fp16 NaNs. |
| 2 | `FacebookAI/xlm-roberta-large` | 560M | 1e-5 (try 8e-6 to 1.5e-5), warmup 0.1 | 5-8 | 16 (or 8×2) | 128 | ~8-10 GB (grad checkpointing if needed) | Strongest multilingual classical option. Run 3+ seeds; small-data collapse happens. |
| 3 | `jhu-clsp/mmBERT-base` | 307M (110M non-embedding) | 3e-5 (sweep 2e-5 to 5e-5), warmup 0.06 | 5-10 | 32 | 128-256 | ~4-6 GB | Modern multilingual model that covers Arabic and Arabizi better. Set `attn_implementation="sdpa"` or `"eager"`. |
| 4 | `Qwen/Qwen2.5-1.5B` or `Qwen/Qwen3-1.7B-Base` via `AutoModelForSequenceClassification` + PEFT LoRA | 1.5-1.7B | 1e-4 to 2e-4 (LoRA r=16, α=32, all linear layers; head fully trained) | 2-4 | 8 (grad accumulation to 16-32) | 128 | ~6-8 GB | Set the pad token. Use fp16 LoRA (no bitsandbytes 4-bit on gfx1031). Llama-3.2-3B fits only tightly. Avoid Gemma in fp16. |
| 5 | `cmarkea/distilcamembert-base-sentiment` fine-tune, and/or `intfloat/multilingual-e5-large-instruct` or `Qwen/Qwen3-Embedding-0.6B` embeddings + LR | 68M / 560M / 0.6B | 3e-5 (distil); LR C via CV | 5-8 | 32 | 128 | ≤3 GB | Cheap, diverse ensemble members. The 5-star review pretraining fits neutral. |

Other inferences:
- Use class-weighted cross-entropy, or tune the neutral threshold on OOF probabilities, since macro-F1 is dominated by the 11% neutral class.
- With 4.4k samples, 5-fold CV over multiple seeds is needed to separate a real gain from the ~±1-2 point noise on a single fold. XLM-T 0.743 is single-fold.
- `almanach/camembert-large` (335M, 2019) is a fallback French-large option if CamemBERTav2 fp16 issues appear.

### Gaps
- No head-to-head evidence on French code-mixed review data exists for any of these models. All rankings are extrapolated from FLUE, XNLI and MTEB results.
- Actual VRAM on ROCm math-SDPA was not measured, so the numbers above are estimates.
