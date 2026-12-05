# Winning techniques from recent text-classification competitions, and which transfer to our setting

Setting: 3-class sentiment (neg/neu/pos), macro-F1, ~4,400 short informal restaurant reviews (~86% French, some English, ~11% Arabic script), neutral ~11%. Unlabeled test.csv may be used. No external data or APIs; local pretrained models allowed. AMD RX 6750 XT 12 GB (gfx1031, ROCm, fp16). Baselines: XLM-T base 0.743 holdout macro-F1, TF-IDF LR 0.715, neutral F1 ~0.47.

Note on sourcing: Kaggle discussion pages (the primary write-ups) could not be fetched; findings come from secondary reviews, winners' GitHub repos and papers. Where a claim comes from general practitioner knowledge rather than a fetched source, it is listed under Inferences or Gaps, not under Cited Findings.

## Q1. What did top solutions do in recent text-classification competitions, and what transfers?

### Takeaway
From 2024 on, the pattern at the top of LLM-era Kaggle NLP competitions is a decoder LLM (Gemma-2-9B, Llama-3-8B, Qwen2.5) fine-tuned with (Q)LoRA as a classifier. Big-to-small distillation, fold ensembling with LoRA weight averaging, and TTA are layered on top. DeBERTa-v3 ensembles with layer-wise LR decay (LLRD), AWP/FGM and thresholds dominated in 2022-2023. For us, the parts that carry over are the LoRA LLM classifier, distillation into a deployable model, fold or seed ensembling and threshold tuning. The 70B-teacher scale does not carry over.

### Cited Findings
- **LMSYS Chatbot Arena (2024), 1st place.** The team trained a large teacher (Llama3-70B or Qwen2-72B) in 5 folds and distilled each fold's predictions into a Gemma2-9B student with KL-divergence loss. They then averaged the five students' LoRA layers into one model, on 8x A100 80GB. — [Nebius review](https://nebius.com/blog/posts/chatbot-arena-competition-review)
- **LMSYS, other placings.** The Nebius author's own 33rd-place solution mentions pseudolabeling, LLM ensembling and training/inference optimizations, without specifics. — [Nebius review](https://nebius.com/blog/posts/chatbot-arena-competition-review)
- **LMSYS, 4th place (gold, of 1,849 teams).** gemma-2-9b-it with LoRA r=64, alpha=16, dropout 0.05, targeting q, k, v, o, gate and up projections, plus a TTA strategy and post-processing at inference. — [4th-place repo (via search summary)](https://awesome.ecosyste.ms/projects/github.com%2Fdaoyuanli2816%2Fkaggle-4th-place-solution-lmsys-chatbot-arena-human-preference-predictions)
- **LMSYS, another gold-zone repo.** 4-bit QLoRA on gemma-2-9b-it and Llama-3.1-8B-Instruct, r=32 on attention projections, plus extra data and TTA. — [Lizhecheng02 repo (search summary)](https://github.imc.re/Lizhecheng02/Kaggle-LMSYS)
- **LMSYS, 3rd place (rbiswasfc).** LLaMA and Gemma (Q)LoRA configs trained with accelerate DDP, about 12-20 h per run on 8 GPUs. The hyperparameters are in the linked Kaggle post, which I could not retrieve. — [rbiswasfc/lmsys-arena](https://github.com/rbiswasfc/lmsys-arena)
- **WSDM Cup 2025 multilingual arena.** A participant repo shows Gemma2-9B fine-tuning as the baseline approach. I found no winner write-up. — [ohmatheus repo](https://awesome.ecosyste.ms/projects/github.com%2Fohmatheus%2Fkaggle_wsdmcup_multilingual_chatbot_arena)
- **LLM - Detect AI Generated Text (2024), 1st place.** (Q)LoRA fine-tuned LLMs and DeBERTa ranking models, with LLMs fine-tuned with a CLM objective on the PERSUADE corpus to generate student-like training essays. — [nhyha/llm-detect-ai](https://github.com/nhyha/llm-detect-ai)
- **Eedi Misconceptions (2024), 1st place (Team MTH 101, Raja Biswas).** A multi-stage retrieve-and-rerank pipeline built on Qwen LLMs. The efficiency prize went to a Qwen2.5-0.5B-based model. A silver solution used a Qwen2.5-32B-Instruct reranker, and 4th place mentions distillation to strengthen the reranker. — [Eedi blog](https://www.eedi.com/news/from-wrong-answers-to-real-insights-how-we-used-a-kaggle-challenge-to-map-student-misconceptions); [silver repo](https://github.com/DaoyuanLi2816/Kaggle-Eedi-Mining-Misconceptions-in-Mathematics-Silver-Medal); [zenn write-up](https://zenn.dev/dalab/articles/e56f7691cc7c8d)
- **Jigsaw Agile Community Rules (2025).** A 15th-place slide deck notes that a diversity-focused ensemble and causal-LM (generative) approaches appeared among top solutions. Public notebooks blended Qwen embeddings with CatBoost/LR. — [15th-place slides (search summary)](https://speakerdeck.com/hasibirok0/map-jigsaw-code-golf-zhen-rifan-rihui-by-guan-dong-kagglerhui-jigsaw-15th-solution)
- **Feedback Prize ELL (2022).** Top DeBERTa solutions used layer-wise LR decay (ULMFiT-motivated) and AWP/FGM adversarial training against overfitting. A paper on DeBERTa + AWP + attention pooling studies the adversarial LR. — [nov05 repo](https://github.com/nov05/kaggle--feedback-prize-ell); [arXiv 2401.05433](https://arxiv.org/abs/2401.05433v1)
- **AES 2.0 (2024).** Even low-ranked solutions used Optuna-optimized thresholds on a regression output for ordinal 1-6 scores. I did not find the winner's write-up. — [nolan-clark repo](https://github.imc.re/nolan-clark/Automated-Essay-Scoring-2.0)
- **Broader evidence: LoRA LLMs vs encoders (2026).** A replication study swapped classifiers into 24 ACL papers (46 test sets). Given the same labels, fine-tuned RoBERTa/DeBERTa closed 59% of the gap to the papers' methods, while LoRA fine-tuning of an open ~27B LLM closed 97%. Prompt optimization with 500 labels closed 72%. — [arXiv 2611.20191](https://arxiv.org/abs/2611.20191)

### Inferences
- Patterns that transfer, ranked by fit to our setting:
  1. A decoder LLM as a sequence classifier with LoRA, at sizes that fit 12 GB.
  2. Ensembling k-fold or multi-seed models, by probability averaging or LoRA averaging.
  3. Distilling soft labels from a strong ensemble into the final model, using pseudo-labels on test.csv.
  4. Threshold/bias tuning of class decision boundaries for macro-F1.
  5. LLRD and AWP/FGM for encoder runs. These are cheap and typically give small gains.
- What does not transfer: 70B teachers (no hardware) and external data (disallowed).
- MLM domain adaptation on train+test text was a standard 2021-2022 Kaggle trick (CommonLit era). With only ~4.4k + test short reviews, the corpus is tiny. Expect at most a small gain (inference, no source fetched).

### Gaps
- I could not retrieve primary write-ups for Jigsaw 2022 (rate severity), the Jigsaw 2025 winner, CommonLit, AES 2.0 1st place, the WSDM Cup winner, or the exact LMSYS 1st/2nd/3rd hyperparameters. The Kaggle discussion pages did not render.

## Q2. Evidence for small-data gains from (a) LoRA LLMs, (b) ordinal treatment, (c) pseudo-labeling, (d) distillation, (e) local augmentation, (f) TTA

### Takeaway
The evidence is strongest for (a) LoRA LLM classifiers and (c)/(d) self-training and distillation. For (b), explicit ordinal losses like CORAL often *hurt* standard F1 on sentiment, so a regression or expected-value head should be tested only as an ensemble member or a threshold device, not as a replacement. For (e) and (f), the evidence for gains on short sentiment text is weak. Local MT round-tripping is defensible under the rules but risks label drift, especially on the neutral class.

### Cited Findings
- **(a) LoRA LLMs beat fine-tuned encoders.** On 46 test sets, LoRA LLM fine-tuning beat RoBERTa/DeBERTa fine-tuning (97% vs 59% of gap closed). — [arXiv 2611.20191](https://arxiv.org/abs/2611.20191)
- **(a) But results vary by setup.** Some studies find LoRA underperforms full fine-tuning for classification (e.g. 81% → 77.8% in one study), with performance rising as LoRA rank increases. — [search summary of Frontiers / PMC studies](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12705377/)
- **(a) Reference recipe.** The HF blog shows LoRA sequence classification for Llama-2 and Mistral vs RoBERTa-large. — [HF blog](https://huggingface.co/blog/Lora-for-sequence-classification-with-Roberta-Llama-Mistral)
- **(b) CORAL underperforms cross-entropy on sentiment.** With BERT-base on SST-5: CORAL 0.450 weighted-F1 / 0.717 MAE vs CE 0.484 / 0.576. On Amazon reviews: CORAL 0.406 vs CE 0.586. A hybrid CE+ordinal log-loss (MLL) gave 0.492 F1 / 0.575 MAE, a marginal gain over CE. — [Exploring Ordinality in Text Classification, arXiv 2405.11775](https://arxiv.org/html/2405.11775v1)
- **(b) Label-semantic methods help on small data.** On SST-5 an entailment formulation reached 0.508 F1 vs CE 0.484, which the authors attribute to the small (~12k) training set. Llama-7B adapters with informative verbalisers beat uninformative ones (60.8 vs 58.6 F1). — [arXiv 2405.11775](https://arxiv.org/html/2405.11775v1)
- **(b) CORN vs CORAL.** CORN drops CORAL's weight-sharing constraint, which substantially improves on CORAL. — [CORN paper, arXiv 2111.08851](https://arxiv.org/abs/2111.08851v4)
- **(b) Ordinal loss on text.** An ordinal log-loss outperformed prior losses on four text-classification benchmarks. — [COLING 2022](https://aclweb.org/anthology/2022.coling-1.407.pdf)
- **(c) Uncertainty-aware self-training (UST).** Using MC-dropout selection and confidence weighting, UST gets within 3% of fully supervised BERT with 20-30 labels/class, and improves on baselines by up to 12%. — [Microsoft Research, UST](https://microsoft.com/en-us/research/?p=670419)
- **(c) SFLM.** Pseudo-labels from a weak view are used to train on a strong view, beating supervised and semi-supervised baselines on 12 benchmarks with only a few in-domain unlabeled examples. — [arXiv 2110.01256](https://arxiv.org/abs/2110.01256)
- **(c) In competitions.** Pseudolabeling was used in LMSYS solutions. — [Nebius review](https://nebius.com/blog/posts/chatbot-arena-competition-review)
- **(d) Distillation.** KL distillation of a strong teacher into a smaller LoRA student was the LMSYS winning ingredient. — [Nebius review](https://nebius.com/blog/posts/chatbot-arena-competition-review)
- **(e) Data augmentation for small-data sentiment.** One study compares BERT/RoBERTa/XLNet with LLM-based augmentation on ~2,000-example binary sentiment. — [arXiv 2311.04139](https://arxiv.org/pdf/2311.04139)
- **(f) TTA.** TTA was used by LMSYS gold solutions, where it swapped response order, a task-specific symmetry. — [4th-place repo](https://awesome.ecosyste.ms/projects/github.com%2Fdaoyuanli2816%2Fkaggle-4th-place-solution-lmsys-chatbot-arena-human-preference-predictions)

### Inferences
- **(b) For neutral specifically.** The useful part of ordinal structure is decision-boundary tuning, not the loss. Train CE (or CE + regression auxiliary), then tune per-class logit offsets or thresholds on OOF predictions to maximize macro-F1. At 11% prevalence, neutral F1 is very sensitive to the neutral bias. A tuned offset can plausibly add several points of neutral F1 and ~1-3 points of macro-F1. This is inference, but standard: macro-F1 rewards over-predicting rare classes relative to argmax. Use OOF from k-fold for tuning, not the 0.743 holdout alone, to avoid overfitting.
- **(b) Expected-value decoding.** Mapping p to E[y] = p_pos − p_neg with two thresholds is a cheap alternative to test on OOF. Expect it to tie or slightly lose against per-class offsets, given the CORAL evidence.
- **(c) Pseudo-labeling with test.csv.** Use soft labels from the ensemble and keep only high-confidence or all with soft targets. Down-weight pseudo-labels (e.g. 0.5). Retrain the student per fold so OOF stays clean: pseudo-labels must come from models not trained on that fold's validation rows. The risk is confirmation bias on neutral, since confident neutral predictions are rare. Consider class-balanced selection.
- **(e) Local MT back-translation.** For example FR→EN→FR with a local NLLB/Marian/M2M model. It is within the letter of "local pretrained models allowed", but it is effectively distilling an MT model's knowledge, so check the organizer's spirit. Main risks: it normalizes informal and code-switched text and can flip subtle neutral/mixed sentiment. Use it only for training augmentation, never to create labels. Expected gain for transformers on short reviews is small (0 to +1 point, inference).
- **(f) TTA for us.** Natural TTAs (e.g. original + lowercased/normalized text, or two max_len/truncation variants) give small, noisy gains. Multi-seed averaging is the more reliable "TTA-like" gain.

### Gaps
- I found no paper directly measuring Qwen2.5/Gemma LoRA vs XLM-R on small French sentiment. I found no paper that reports per-class neutral F1 under ordinal vs CE heads.

## Q3. Practical recipes: LoRA hyperparameters, memory on 12 GB, QLoRA on ROCm RDNA2

### Takeaway
Use AutoModelForSequenceClassification + peft LoRA (task_type SEQ_CLS, with the `score` head in modules_to_save), r 16-64, all linear projections, LR ~1e-4 to 2e-4, 2-4 epochs, fp16 + gradient checkpointing. At max_len 128, 0.5B-4B models fit in 12 GB in fp16 without quantization. bitsandbytes PyPI wheels now officially list RDNA2 targets (gfx1030; gfx1031 for ROCm ≥7.14), so 4-bit QLoRA for 7-9B models is possible but should be smoke-tested.

### Cited Findings
- **Gold-zone LoRA configs for Gemma-2-9B classification.** One used r=64, alpha=16, dropout 0.05 on q, k, v, o, gate and up. — [4th place](https://awesome.ecosyste.ms/projects/github.com%2Fdaoyuanli2816%2Fkaggle-4th-place-solution-lmsys-chatbot-arena-human-preference-predictions)
- **Another gold-zone config.** r=32 on attention projections with 4-bit QLoRA. — [Lizhecheng02](https://github.imc.re/Lizhecheng02/Kaggle-LMSYS)
- **bitsandbytes on AMD ROCm.** The docs state all features are supported for both consumer RDNA and CDNA. Linux PyPI wheels for ROCm 6.4.4-7.2.4 target RDNA gfx1030, gfx110x, gfx115x and gfx120x. Wheels for ROCm 7.14.0 and 10.0.0 add gfx1031-gfx1036. Building from source supports `-DBNB_ROCM_ARCH`. — [HF bitsandbytes installation docs](https://huggingface.co/docs/bitsandbytes/main/en/installation)
- **Older picture, now superseded.** The earlier ROCm fork listed only gfx1100 among RDNA targets and left 4-bit blank. The 0.50.0 notes validated the 4-bit GEMM on gfx1100/1201/1151. — [ROCm/bitsandbytes](https://github.com/ROCm/bitsandbytes); [0.50.0 mirror](https://sourceforge.net/projects/bitsandbytes.mirror/files/0.50.0/)

### Inferences
- **Memory estimates (my arithmetic, not sourced).** Weights alone in fp16 are ~2 bytes/param: 0.5B ≈ 1 GB, 1.5B ≈ 3 GB, 3B ≈ 6 GB, 4B ≈ 8 GB. LoRA params plus AdamW states are small (<0.3 GB at r=16-64). With gradient checkpointing at max_len 128 and batch 16, activations are ≲1-2 GB.
  - 0.5B, 1.5B and 3B fit comfortably.
  - 4B is tight but should fit at batch 8.
  - 7-9B needs 4-bit (≈4.5-6 GB of weights) via QLoRA.
- **fp16 caution.** Keep the LoRA adapters and score head in fp32, or use torch autocast with a GradScaler, because pure-fp16 LoRA can diverge. Gemma-2 is known to be unstable in fp16 (it was trained in bf16), so prefer Qwen2.5/Qwen3 or Llama-3.2 for fp16 on RDNA2, which lacks fast bf16 (inference).
- **gfx1031 on ROCm < 7.14.** It is commonly run with `HSA_OVERRIDE_GFX_VERSION=10.3.0` (masquerading as gfx1030). This is widely used community practice that I did not verify here.
- **Suggested starting recipe.** These are inference from the competition configs plus common peft practice:
  - LoRA: r=16 (try 32/64), alpha=32, dropout 0.05, targeting all linear layers (q, k, v, o, gate, up, down), modules_to_save=["score"].
  - Optimizer: LR 1e-4 for 3-4B or 2e-4 for 0.5-1.5B, cosine schedule, 5-10% warmup, 2-3 epochs, effective batch 16-32, weight decay 0.01.
  - Model setup: set `pad_token_id` (Qwen has a pad token; Llama needs one assigned), with last-token pooling handled by the HF class.
  - Short-text option: prefix a brief instruction such as "Review: … Sentiment:", which often helps decoders (cf. the informative-verbaliser result above).
- **Multilingual base choice.** Qwen2.5 (1.5B/3B) and Qwen3 have good French and reasonable Arabic coverage. Gemma-2-2B and Llama-3.2-3B are alternatives. Inference: all are multilingual-pretrained, but I did not benchmark them on French sentiment.

### Gaps
- I found no first-hand report of bitsandbytes 4-bit training stability specifically on an RX 6750 XT. I found no published VRAM tables for these model sizes at max_len 128.

## Q4. Ranked top-6 techniques for our case (expected gain, cost)

### Takeaway
Spend first on cheap decision-boundary work and ensembling, then on a Qwen 1.5-3B LoRA classifier. After that, distill and pseudo-label with test.csv. The gain estimates below are inference unless a source is cited. All should be measured with 5-fold OOF macro-F1, not just the single holdout.

### Cited Findings
- LoRA LLMs outperform fine-tuned encoders on many classification tasks. — [arXiv 2611.20191](https://arxiv.org/abs/2611.20191)
- Distillation, fold ensembling and LoRA averaging were the LMSYS winning ingredients. — [Nebius](https://nebius.com/blog/posts/chatbot-arena-competition-review)
- Self-training helps small-label PLM classification. — [UST](https://microsoft.com/en-us/research/?p=670419); [SFLM](https://arxiv.org/abs/2110.01256)
- CORAL-style ordinal heads tend to hurt F1 on sentiment, while hybrid CE+ordinal is ~neutral to slightly positive. — [arXiv 2405.11775](https://arxiv.org/html/2405.11775v1)
- Threshold optimization on ordinal outputs is standard in Kaggle scoring competitions. — [AES 2.0 repo](https://github.imc.re/nolan-clark/Automated-Essay-Scoring-2.0)

### Inferences
Ranked list (gains are inference):
1. **Per-class logit-offset / threshold tuning for macro-F1 on 5-fold OOF**, plus class-weighted or focal CE. Expected +1 to +3 macro-F1, mostly on neutral. Cost: minutes.
2. **Qwen2.5-1.5B/3B (or Qwen3-1.7B/4B) LoRA sequence classifier, fp16 + gradient checkpointing, 5-fold.** Expected +2 to +5 over XLM-T base. Supported directionally by arXiv 2611.20191 and Kaggle practice; the magnitude is inference. Cost: ~0.5-2 GPU-hours per fold set on a 6750 XT.
3. **Heterogeneous ensemble**: LLM-LoRA folds + XLM-T/XLM-R folds + TF-IDF LR, with weights tuned on OOF, then step 1 on top. Expected +1 to +2. Cost: low once models exist.
4. **Pseudo-labeling / distillation using test.csv**: soft-label the unlabeled test text with the ensemble, then retrain the students (or a single deployable model) on train + soft test, keeping OOF hygiene. Expected +0.5 to +2. Cost: one extra training round.
5. **Encoder training tricks** for the XLM-R members: LLRD (~0.8-0.9), FGM/AWP from epoch 2, multi-seed averaging, and optionally MLM continued pretraining on train+test text. Expected +0.5 to +1.5 combined. Cost: low to moderate.
6. **Bigger model via 4-bit QLoRA** (Qwen2.5-7B / Llama-3.1-8B / Gemma-2-9B). This is now officially possible on RDNA2 via bitsandbytes wheels, but needs a smoke test. Expected +0.5 to +2 over the 3B model, uncertain. Cost: high (slow, ROCm risk). Its best use is as a teacher for step 4.

Not recommended as a primary bet:
- CORAL/CORN heads (evidence negative-to-neutral). Use only as an auxiliary regression head or an ensemble member.
- Back-translation with a local MT model: allowed in letter, small expected gain, risk of label drift on neutral. Ask organizers if in doubt.
- TTA beyond multi-seed averaging.

### Gaps
- No source gives expected gains for these techniques on a ~4k-example, 3-class French review dataset. All magnitudes above are estimates to be validated with OOF experiments.
