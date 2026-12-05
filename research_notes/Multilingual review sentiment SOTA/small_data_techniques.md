# Small-data training techniques for macro-F1 on 3-class code-switched (EN/FR/AR/Darija/Arabizi) sentiment with a minority neutral class

Context assumed: about 4,400 labeled short reviews, 3 classes, neutral underrepresented, metric macro-F1, no external labeled data, no LLM APIs, test.csv (unlabeled) usable.

Note on evidence strength: sources marked "(fetched)" were read in full text during this research. Sources marked "(canonical, not re-fetched)" are well-known primary papers cited by their arXiv URL. Their headline claims are stated conservatively, and exact numbers from them that I did not verify this session are listed under Gaps.

---

## 1. Class imbalance: weighted CE vs focal vs oversampling vs post-hoc logit-bias / threshold tuning on OOF

### Takeaway
No reliable evidence shows focal loss consistently beating plain or class-weighted CE on macro-F1 for transformer text classifiers. The most principled and cheapest lever for a minority middle class is post-hoc logit adjustment: add a per-class bias to the logits (equivalently, multiply probabilities by per-class weights), tuned on out-of-fold (OOF) predictions to maximise macro-F1. Train with plain CE or mildly weighted CE, then adjust after training.

### Cited Findings
- Menon et al. (ICLR 2021) propose logit adjustment by label frequencies, either post-hoc on a trained model or inside the loss. Both versions are reported as effective on four real-world long-tailed datasets. The post-hoc form subtracts tau·log(prior) from the logits. — [Long-tail learning via logit adjustment](https://arxiv.org/abs/2007.07314)
- Prior2Posterior (2024) argues that the label-frequency prior is only an approximation. It estimates the model's *effective* prior from its own predicted probabilities and reports more consistent gains across training paradigms. This supports tuning the bias empirically (for example on OOF) rather than fixing it at log(class frequency). It also notes that post-hoc logit adjustment was derived for models trained with plain CE. — [Prior2Posterior](https://arxiv.org/html/2412.16540v1)
- A 2025 controlled preprint (BERT-base and DistilBERT, medical abstracts) compared plain CE, class-weighted CE and focal loss. Plain CE gave the best balance, and the authors argue that reweighting or focal modulation "may amplify noise and harm macro-F1" by over-emphasising ambiguous examples. Caveats: one dataset, a single seed. — [Lightweight Baselines for Medical Abstract Classification](https://arxiv.org/html/2510.10025v2)
- A 2025 transformer emotion-detection study found a simple weighted loss improved metrics across BERT, RoBERTa and BART, but unevenly across classes. A 2025 food-hazard study found augmentation (EDA) more effective than focal loss for imbalance. A 2021 Chinese emergency-domain paper argues focal loss down-weights hard minority examples too much when p is small. (Summarised from search results; full texts not checked.) — [arXiv 2104.04197](https://arxiv.org/pdf/2104.04197); [arXiv 2507.11384](https://arxiv.org/pdf/2507.11384v3)
- In a directly relevant 3-class Moroccan Darija Arabizi study (2,788 comments, class ratio 13.7% negative / 19.5% neutral / 66.9% positive), a char 3–5-gram TF-IDF linear SVM with `class_weight='balanced'` reached 0.649 accuracy (second best) but only 0.471 macro-F1. The thesis calls this an "imbalance trap": accuracy and macro-F1 rank models differently. Model ranking differences came "almost entirely from the minority classes" (neutral F1 ranged 0.338–0.458 across models). — [Krajanowski, Leiden thesis 2025–26 (fetched)](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf)
- The same thesis reports inter-annotator agreement on 589 comments of only Po=0.589, Cohen's κ=0.219, with disagreement concentrated "on the negative–neutral boundary". The neutral class in Darija/Arabizi sentiment is therefore intrinsically noisy, which caps attainable neutral F1. — [Krajanowski thesis (fetched)](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf)
- Focal loss was designed for dense object detection with extreme foreground/background imbalance (on the order of 1:1000), not for a 3-class problem with roughly 1:3 imbalance. — [Lin et al., Focal Loss](https://arxiv.org/pdf/1708.02002)

### Inferences
- **Recommended recipe:**
  1. Train with plain CE, or CE with *softened* class weights (for example w_c ∝ (1/freq_c)^0.5, normalised to mean 1), plus mild label smoothing (0.05–0.1).
  2. Collect OOF softmax probabilities from K-fold CV.
  3. Tune a 3-vector bias b (fix b_pos=0 and search b_neg and b_neu, since only 2 degrees of freedom matter) so that argmax(log p + b) maximises OOF macro-F1. Use a grid of about [-2, 2] in 0.05 steps (about 6,400 evaluations, trivial), or `scipy.optimize` Nelder-Mead from several starts.
  4. Apply the same b to the averaged test logits.
  - Equivalent form: multiply probabilities by class weights and renormalise.
  - Start from b = -tau·log(prior) with tau ∈ {0.5, 1} as a sanity check against the Menon post-hoc form.
- **Overfitting guard for the bias:** with about 4.4k OOF rows, 2 free parameters are low-risk. Still, nested-check it: tune on folds 1–4 OOF, evaluate on fold 5, and rotate. Expect the tuned bias to be smooth rather than spiky, so pick the centre of a plateau rather than the single argmax.
- **Expected gain:** for a minority-middle-class problem, post-hoc bias tuning typically moves the neutral recall/precision trade-off to its F1-optimal point. Gains of about +1 to +3 macro-F1 points over raw argmax are plausible when the model is trained with unweighted CE. I found no source giving a number for this exact setting, so this is an inference.
- **Ordering of levers:** post-hoc bias ≥ softened class weights > oversampling > focal loss. Oversampling with transformers duplicates rare examples and encourages memorisation over multiple epochs. It is broadly equivalent to weighting but noisier. Do **not** stack heavy class weights *and* post-hoc bias, because the bias tuning will undo the weights. Pick one training-time scheme and let the bias tune the rest.
- Because the neutral class is boundary-noisy, report and tune with **several seeds** and treat improvements below about 0.5 macro-F1 as noise.

### Gaps
- No head-to-head study found that compares weighted CE, focal loss, oversampling and post-hoc bias on 3-class Arabic or Darija sentiment with macro-F1.
- No source quantified the typical macro-F1 gain from OOF threshold or bias tuning in NLP Kaggle competitions. Lipton et al. ("Optimal thresholding of classifiers to maximize F1", arXiv 1402.1892) is the classic theoretical reference but predates 2019 and was not re-fetched.

---

## 2. Fine-tuning stability on small data (LR, epochs, warmup, LLRD, re-init, R-Drop, multi-sample dropout, SWA/EMA, AWP/FGM, label smoothing)

### Takeaway
The best-evidenced stabilisers are: bias-corrected AdamW (the default in modern PyTorch/HF), a small LR (1e-5 to 3e-5), linear warmup of about 10%, and training *longer* than 3 epochs with frequent evaluation. Re-initialising the top 1–3 layers helps moderately. LLRD and mixout give inconsistent gains once Adam is debiased. R-Drop gives about +1 point on GLUE. AWP and EMA/SWA are Kaggle staples with anecdotal but repeated support.

### Cited Findings
- **Zhang et al., "Revisiting Few-sample BERT Fine-tuning" (ICLR 2021), fetched.** Setup: BERT-large, peak LR 2e-5, linear warmup over the first 10% of steps, then linear decay, gradient clipping at norm 1. Findings:
  - Omitting Adam bias correction (BERTAdam) is a main cause of degenerate runs on small data.
  - "The top layers of the pre-trained BERT model provide a bad initialization point." Re-initialising the pooler plus the top L blocks "consistently improves mean performance on all the datasets" and usually lowers variance. Gains already appear with pooler-only re-init. Performance plateaus or falls for large L (L=10 hurt). The best L varies by dataset; L=1–3 are shown as helping.
  - The 3-epoch default is sub-optimal. On 1k-example datasets (3 epochs ≈ 96 steps), they tuned {200, 400, 800, 1600, 3200} iterations. Training longer improved performance and stability, especially at 1k examples, and narrowed the gap between standard fine-tuning and Re-init.
  - With debiased Adam, previously proposed methods give "less pronounced benefits". "LLRD and Mixout show less consistent performance impact." There was "no noticeable improvement using pre-trained weight decay and conventional weight decay". Their LLRD grid: LR ∈ {2e-5, 5e-5, 1e-4}, decay ∈ {0.9, 0.95}.
  - Recommends "a moderate number of random trials (i.e., 5 or 10)". Expected *test* performance deteriorates with too many trials because selection overfits the validation set.
  - Source: [arXiv 2006.05987 (fetched)](https://arxiv.org/pdf/2006.05987); code with re-init and debiasing flags: [asappresearch/revisit-bert-finetuning](https://www.github.com/asappresearch/revisit-bert-finetuning)
- **Mosbach et al., "On the Stability of Fine-tuning BERT" (ICLR 2021), fetched.**
  - Instability comes from optimisation difficulty (vanishing gradients), not catastrophic forgetting or small dataset size per se. The remaining variance is generalisation variance.
  - Recipe ("simple but strong baseline"): Adam *with* bias correction, LR 2e-5, **20 epochs** instead of 3, linear warmup over 10% then linear decay, batch 16, dropout 0.1, weight decay 0.01.
  - Dev results over 25 seeds (BERT-large), default → recipe:

    | Dataset | std | mean | max |
    |---|---|---|---|
    | RTE acc | 4.5 → 2.7 | 50.9 → 67.3 | 67.5 → 71.1 |
    | MRPC F1 | 3.9 → 0.8 | 84.0 → 90.3 | 91.2 → 91.7 |
    | CoLA MCC | 25.6 → 1.8 | 45.6 → 62.1 | 64.6 → 65.3 |

  - Source: [arXiv 2006.04884 (fetched)](https://arxiv.org/html/2006.04884v3)
- **R-Drop (NeurIPS 2021):** adds a bidirectional KL term between two dropout-perturbed forward passes. Average GLUE dev improvement is +1.21 over BERT-base and +0.80 over RoBERTa-large. α=1.0 is "a good choice for most tasks". Cost is about 2× forward compute per step. — [R-Drop, arXiv 2106.14448](https://arxiv.org/pdf/2106.14448)
- **Directly relevant LR sensitivity:** on 3-class Darija Arabizi, DarijaBERT-arabizi was stable across LR {1e-5, 2e-5, 3e-5} range tested (macro-F1 0.553–0.560, seed std ≤ 0.009; best macro-F1 0.560 at LR 1e-5). XLM-R "collapse[s] at higher learning rates" (macro-F1 0.38–0.43). Protocol: stratified 5-fold × 5 seeds, with 10% of each training fold held out for early stopping. — [Krajanowski thesis (fetched)](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf)
- **AWP in Kaggle NLP:**
  - The Feedback Prize – ELL 1st-place team used AWP (adversarial weight perturbation) plus pseudo-labeling from earlier Feedback Prize data. — [Kaggle winners walkthrough summary](https://recapio.com/digest/kaggle-winners-walkthroughs-feedback-prize-ell-competition-with-team-autox-rohit-yevhenii-by-kaggle)
  - A Feedback Prize 2nd-place (efficiency) write-up reports AWP "helps stabilize training", was introduced to Kaggle by an earlier Feedback Prize winning solution, and "requires some hyperparameter tuning and a longer run". The same write-up lists SWA / full-data training among its techniques. — [W&B report: How To Build an Efficient NLP Model](https://wandb.ai/darek/fbck/reports/How-To-Build-an-Efficient-NLP-Model--VmlldzoyNTE5MDEx)
- **Canonical references (not re-fetched):**
  - Multi-sample dropout (Inoue 2019): several dropout masks on the head, losses averaged. — [arXiv 1905.09788](https://arxiv.org/abs/1905.09788)
  - SWA (Izmailov et al. 2018): average weights along the trajectory for flatter optima. — [arXiv 1803.05407](https://arxiv.org/abs/1803.05407)
  - FGM / adversarial training for text (Miyato et al.): perturb embeddings. — [arXiv 1605.07725](https://arxiv.org/abs/1605.07725)
  - AWP (Wu et al. 2020). — [arXiv 2004.05884](https://arxiv.org/abs/2004.05884)
  - Label smoothing (Müller et al. 2019): improves calibration. — [arXiv 1906.02629](https://arxiv.org/abs/1906.02629)

### Inferences
Recommended defaults for about 4.4k short texts with a base-size encoder (MARBERTv2, DziriBERT, DarijaBERT-arabizi, XLM-R-base, mDeBERTa-v3-base):

**Optimiser and schedule**
- **Optimiser:** AdamW (bias-corrected), weight decay 0.01, gradient clipping at 1.0.
- **LR:** 2e-5 for base models; 1e-5 for XLM-R-large or mDeBERTa (large models collapse more easily). Classifier head LR 10–50× higher (1e-3 to 5e-4).
- **Batch size:** 16–32. Max length 64–128 tokens for short reviews.
- **Epochs:** 5–10 with evaluation every half epoch and best-checkpoint selection on the fold's validation macro-F1. On about 3.5k training rows per fold, 3 epochs is only about 330 steps at batch 32, below the 400–1,600 steps where Zhang et al. saw gains on 1k data.
- **Warmup:** 6–10% linear, then linear or cosine decay.

**Optional stabilisers**
- **LLRD:** 0.9–0.95. Optional, with inconsistent gains per Zhang et al. Worth trying for XLM-R and mDeBERTa.
- **Re-init:** top 1–2 layers plus pooler. A cheap A/B; expect variance reduction more than mean gain when training is long enough.
- **R-Drop:** α=1 (try 0.5–4). Expect about +0.5–1 point and lower variance, at 2× compute. Alternatively use multi-sample dropout (5 masks, p 0.1–0.5) on the head, which is very cheap.
- **EMA of weights:** decay 0.999 (try 0.99–0.9995 for few steps), or SWA over the last 30–50% of training. Cheap, and usually reduces seed variance.
- **AWP:** adv_lr about 1e-4 to 1e-3, adv_eps about 1e-3 to 1e-2, starting after epoch 1. FGM on embeddings uses ε about 0.5–1.0. Both double compute and need tuning; these hyperparameter ranges are common Kaggle values, not taken from the sources above.
- **Label smoothing:** 0.05–0.1. Particularly sensible here because the neutral boundary is noisy (κ≈0.22 in comparable data). Note it interacts with post-hoc calibration: tune the bias *after* smoothing.

**Priority order** (given limited compute): longer training with debiased Adam and eval-based checkpointing → multi-seed / K-fold averaging (section 3) → EMA/SWA → R-Drop or multi-sample dropout → re-init → AWP/FGM → LLRD.

### Gaps
- No source quantified gains from EMA/SWA, multi-sample dropout or AWP/FGM specifically for small-data text classification with macro-F1. Kaggle evidence is anecdotal; the write-ups found give no ablation numbers.
- No paper tested these stabilisers on Arabic, Darija or code-switched data.

---

## 3. Ensembling: K-fold, multi-seed, blending TF-IDF char-n-gram linear models with transformers

### Takeaway
K-fold CV ensembles with multi-seed averaging are standard in winning Kaggle NLP solutions and directly address the high seed variance of small-data fine-tuning. Blending in a char n-gram TF-IDF linear model is cheap and particularly suited to noisy Arabizi spellings. Tune blend weights and the class bias jointly on OOF predictions.

### Cited Findings
- On 3-class Darija Arabizi, a char 3–5-gram TF-IDF (min_df=2) + linear SVM (`class_weight='balanced'`) scored 0.471 macro-F1. That is close to MARBERTv2 and mBERT (0.46–0.48) and above XLM-R (0.38–0.43), but well below DarijaBERT-arabizi (0.560). The char-level model "handle[s] multiple spellings of the same word in Arabizi". — [Krajanowski thesis (fetched)](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf)
- A 2025 shared-task system blended TF-IDF LR (word 1–3-grams plus char 3–5-grams, 50k features each, C=10) with DeBERTa-v3-small. The authors report the n-gram model performed best locally and the transformer added a smaller contextual signal. — [CEUR-WS Vol-4283 paper420](https://ceur-ws.org/Vol-4283/paper420.pdf)
- In Jigsaw Toxic Severity work, the best TF-IDF setup used `analyzer='char_wb'`, ngram (3,5), about 30k features, with ridge regression. — [arXiv 2206.13284](https://arxiv.org/pdf/2206.13284)
- The AHaSIS 2025 shared task (3-class positive/neutral/negative hotel reviews in Saudi and Moroccan Darija) was won by a stacked ensemble of Arabic transformers (iWAN-NLP), with a top F1 of 0.81. — [AHaSIS overview, arXiv 2511.13335](https://arxiv.org/abs/2511.13335); [proceedings](https://aclanthology.org/2025.ranlp-ahasis)
- A PeerJ CS study reports a transformer-based ensemble for dialectal Arabic sentiment classification (title-level evidence only; numbers not checked). — [PeerJ CS 2644](https://peerj.com/articles/cs-2644)
- The Feedback Prize ELL winners found column-level ensembling beat model-level ensembling, showing that ensemble weighting granularity matters. — [walkthrough summary](https://recapio.com/digest/kaggle-winners-walkthroughs-feedback-prize-ell-competition-with-team-autox-rohit-yevhenii-by-kaggle)
- Zhang et al. caution that selecting the best of many seeds overfits validation, and recommend 5–10 trials. This argues for *averaging* seeds rather than *selecting* the best one. — [arXiv 2006.05987 (fetched)](https://arxiv.org/pdf/2006.05987)

### Inferences
**Protocol**
- Use one fixed stratified 5-fold split (stratify on label, and on script type if available: Arabic script / Latin-Arabizi / French / mixed). Train each model type on every fold, with 2–3 seeds per fold if compute allows.
- Average fold models' softmax probabilities, or logits, on test.
- Use the same folds for every model so OOF predictions are comparable.

**Diversity sources**, in order of expected value:
1. Different backbones: a Darija-specific model (DziriBERT for Algerian, DarijaBERT-arabizi/mix) plus an Arabic dialect model (MARBERTv2) plus a multilingual model (XLM-R or mDeBERTa-v3, which handle French and English).
2. A char-wb 1–5-gram TF-IDF + LogisticRegression or calibrated LinearSVC.
3. Seeds.

**Blending**
- Weighted average of probabilities, with weights found by `scipy.optimize.minimize` on OOF macro-F1 (or on OOF log-loss, then bias-tune for macro-F1).
- Or stack with a multinomial LR on concatenated OOF probabilities (low capacity, C about 0.1–1).
- Then apply the per-class bias from section 1 *after* blending. Tune weights and bias in one nested-CV loop to avoid optimistic OOF estimates.

**Expected gains**
- Fold/seed averaging typically removes most of the seed variance (seed std in comparable data is about 0.01 macro-F1) and adds about +0.5 to +2 points.
- A TF-IDF blend typically adds +0 to +1 point when the transformer is strong. It adds more if the transformer is weak on Arabizi. These magnitudes are an inference from Kaggle practice; no source in this research quantifies them.

### Gaps
- No Kaggle write-up found with published blend weights for TF-IDF plus transformer. No quantified gains for multi-seed averaging on small sentiment datasets.
- The AHaSIS overview's per-system ablations (ensemble vs single model) were not checked.

---

## 4. SetFit / sentence-embedding + LR vs full fine-tuning at ~4k examples

### Takeaway
SetFit's advantage is concentrated in the few-shot regime: about 8–64 examples per class. At about 4.4k examples (over 1,000 per class), full fine-tuning of a domain-matched encoder should match or beat it. SetFit with a multilingual sentence encoder is useful mainly as a cheap, diverse ensemble member.

### Cited Findings
- SetFit fine-tunes a Sentence Transformer contrastively on a few labeled pairs, typically 8–16 per class, then trains a classification head on the embeddings. — [SetFit paper, arXiv 2209.11055](https://arxiv.org/pdf/2209.11055); [HF blog](https://huggingface.co/blog/setfit)
- SetFit MPNet beats the standard fine-tuning baseline by an average of 19.3 points at N=8 per class. The gap shrinks to 5.6 points at N=64. Full-data fine-tuning is reported only as a reference upper bound. — [arXiv 2209.11055](https://arxiv.org/pdf/2209.11055)
- On Customer Reviews sentiment, SetFit with 8 examples per class is "competitive with fine-tuning RoBERTa Large on the full training set of 3k examples". — [SetFit GitHub README](https://github.com/huggingface/setfit)
- On the RAFT benchmark, the RoBERTa-based SetFit variant trails T-Few 11B by 4.5 points while being more than 30× smaller. — [arXiv 2209.11055](https://arxiv.org/pdf/2209.11055)
- Domain fit dominates scale for Darija Arabizi: 170M DarijaBERT-arabizi beat 278M XLM-R by 0.13 macro-F1. This suggests the encoder choice inside SetFit matters more than the method; generic multilingual sentence encoders are not trained on Arabizi. — [Krajanowski thesis (fetched)](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf)

### Inferences
- The shrinking gap from N=8 to N=64 implies SetFit's relative advantage likely disappears or reverses by N≈1,000+ per class. At that size, the contrastive pair generation also becomes very large (pairs grow quadratically) and needs subsampling, for example `num_iterations` about 5–20.
- **Practical use:**
  - (a) Frozen embeddings (e.g. `paraphrase-multilingual-mpnet-base-v2`, LaBSE, multilingual-e5) + LogisticRegression (C about 1, `class_weight='balanced'`) as a 5-minute baseline and ensemble member.
  - (b) SetFit with 1 epoch of contrastive training, body LR 2e-5, about 20 pairs per example, as another diverse member.
  - Do not expect either to beat a properly fine-tuned DziriBERT / DarijaBERT / MARBERT on this data.

### Gaps
- No published comparison found of SetFit vs full fine-tuning at about 1k examples per class, or on Arabic/Darija/Arabizi data.

---

## 5. Text normalization for Arabic / Darija / Arabizi (diacritics, tatweel, alef/ya/ta-marbuta, elongation, emoji, transliteration)

### Takeaway
Light, pretraining-matched normalization is supported: diacritic and tatweel removal, elongation collapsing, and URL/user masking. Use the backbone's own preprocessing where it exists (e.g. AraBERT's preprocessor). Aggressive alef/ya/ta-marbuta merging only helps if the pretrained model was trained that way. Arabizi→Arabic transliteration helped shallow classifiers in older work, but there is no evidence it helps an Arabizi-aware transformer (DziriBERT, DarijaBERT-arabizi) that already sees Latin script. Emojis should be kept, since they are strong sentiment cues.

### Cited Findings
- A RANLP 2025 AHaSIS system used a tool that replicates AraBERT's pretraining preprocessing: diacritic (tashkeel) removal, tatweel removal, and normalization of character variants. This points to matching preprocessing to pretraining. Another AHaSIS system used "minimal" preprocessing. No ablation was found. — [AHaSIS paper 5](https://aclanthology.org/anthology-files/pdf/ranlp/2025.ranlp-ahasis.5.pdf); [AHaSIS paper 2](https://aclanthology.org/anthology-files/pdf/ranlp/2025.ranlp-ahasis.2.pdf)
- A 2026 OSACT paper (MARBERT) studies "advanced normalization rules in reducing lexical sparsity across regional dialects" and concludes that dialect-aware preprocessing helps. The numeric comparison was not verified. — [OSACT 2026.osact-1.43](https://aclanthology.org/2026.osact-1.43/)
- One AHaSIS shared-task paper found MARBERTv2 consistently outperformed AraBERT. Removing the explicit dialect tag from the input slightly *improved* performance. (Search snippet; paper not fetched.) — [AHaSIS paper 13](https://aclanthology.org/anthology-files/pdf/ranlp/2025.ranlp-ahasis.13.pdf)
- Arabizi transliteration evidence:
  - Guellil et al. (WASSA 2018) transliterate Arabizi to Arabic and then classify with shallow classifiers, reaching F1 up to 78% with manual and 76% with automatic transliteration. — [ACL W18-6249](https://aclanthology.org/W18-6249/)
  - A Springer chapter reports "consistent improvement after applying transliteration", up to 92% F1. — [Springer 10.1007/978-3-030-34614-0_6](https://link.springer.com/chapter/10.1007/978-3-030-34614-0_6)
  - Muller et al. (2020), as cited in NArabizi work, report that high-quality transliteration can improve model accuracy. — [arXiv 2105.07400](https://arxiv.org/pdf/2105.07400.pdf)
- DziriBERT (pretrained on about 1M Algerian tweets in both scripts) is reported to beat existing models "especially when dealing with the Roman script". It was evaluated on NArabizi (1,279 sentences, 4 classes). — [DziriBERT, arXiv 2109.12346](https://arxiv.org/pdf/2109.12346)
- In Darija Arabizi, phonemic digits (3, 7, 9 for ع, ح, ق) and French/English code-switching are flagged hard cases. The thesis also stratified error analysis by digit density. — [Krajanowski thesis (fetched)](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf)

### Inferences
**Safe normalization pipeline** (apply identically to train and test):
1. Unicode NFKC.
2. Remove Arabic diacritics (U+064B–U+0652, U+0670) and tatweel (U+0640).
3. Collapse character elongation: three or more repeats → 2. Apply to both Arabic and Latin, so "bzzzzaf" → "bzzaf" and "هههههه" → "هه". Keep 2 rather than 1, because the elongation itself is a sentiment-intensity cue.
4. Mask URLs, @users and numbers that are not Arabizi digits.
5. Do **not** strip the digits 2, 3, 5, 7, 9 inside Latin-letter tokens, since they are Arabizi letters.
6. Lowercase Latin text.
7. Only apply alef (أإآ→ا), alef-maqsura (ى→ي) and ta-marbuta (ة→ه) merging if the backbone's pretraining did so. For example, use `arabert.preprocess.ArabertPreprocessor` for AraBERT. MARBERT and DziriBERT were pretrained on raw tweets.

A/B test each step with a fixed 5-fold, 3-seed protocol. Expect effects of under ±1 point.

**Emojis:** keep them in the text (most tokenizers cover common emojis or map them to UNK). For the TF-IDF model, also add emoji tokens and an emoji polarity count as explicit features. Optionally, for models whose tokenizers map emojis to UNK, append an emoji→text description (e.g. via the `emoji` package's `demojize`). This is unverified in the sources found.

**Arabizi→Arabic transliteration:**
- Low priority for transformer backbones that saw Arabizi in pretraining (DziriBERT, DarijaBERT-arabizi).
- Potentially useful as *augmentation* or as an extra view for Arabic-script-only models such as MARBERT.
- Evidence of gains is from pre-transformer shallow classifiers.
- Risk: noisy rule-based transliteration adds errors on French words mixed into Arabizi.

### Gaps
- No quantified ablation of individual normalization steps for transformer models on Darija or Arabizi was found. The OSACT 2026 paper may contain one but was not fetched.
- No evidence found on emoji handling for Arabic or Darija sentiment transformers.

---

## 6. Pseudo-labeling on the unlabeled test set

### Takeaway
Self-training with confidence-filtered pseudo-labels from a strong K-fold ensemble is a standard Kaggle gain and can help few-shot text classification. The main risk is confirmation bias, especially for the noisy, minority neutral class. Use only high-confidence pseudo-labels, enforce class balance, and validate with OOF that never uses pseudo-labels derived from its own fold.

### Cited Findings
- Uncertainty-aware self-training (UST, Mukherjee & Awadallah, NeurIPS 2020) reports an average gain of about 12% in few-shot text classification without auxiliary resources. That setting is far smaller than 4.4k labels, so expect much smaller gains here. — [UST NeurIPS 2020](https://microsoft.com/en-us/research/uploads/prod/2020/06/ust_neurips_2020.pdf)
- Confirmation bias is the central risk: when the teacher memorises biases and produces wrong pseudo-labels, the student is reinforced on them. — [AAAI 21391](https://ojs.aaai.org/index.php/AAAI/article/view/21391/21140)
- Noisy pseudo-labels accumulate over iterations ("semantic drift"), so the error rate soars. — [arXiv 2401.00575](https://arxiv.org/html/2401.00575v1)
- Common mitigations: masking low-confidence teacher predictions (Xie et al. 2020), uncertainty-based selection, and neighbourhood regularisation. — [AUM-ST, EMNLP Findings 2022](https://preview.aclanthology.org/fix_video/2022.findings-emnlp.350.pdf); [Neighborhood-Regularized Self-Training](https://arxiv.org/pdf/2301.03726)
- The Feedback Prize ELL 1st-place solution used pseudo-labeled data from earlier competitions, with careful batch-size handling. — [walkthrough summary](https://recapio.com/digest/kaggle-winners-walkthroughs-feedback-prize-ell-competition-with-team-autox-rohit-yevhenii-by-kaggle)

### Inferences
**Recipe**
1. Train a K-fold ensemble.
2. Predict test probabilities and apply the tuned bias.
3. Keep test rows with max prob ≥ τ. Use a per-class τ, for example ≥0.9 for positive/negative and ≥0.7–0.8 for neutral. Cap neutral pseudo-labels at the training neutral ratio.
4. Use **soft** labels (the ensemble probabilities) with a loss weight of 0.3–0.5 relative to gold, or hard labels for only the most confident 30–50%.
5. Retrain the fold models on gold-train-fold + pseudo, and evaluate only on the gold val fold. Do **not** add the pseudo-labeled test rows to validation.
6. Do one round, two at most.

**When it helps:** when test and train distributions differ (for example a different script or dialect mix in test), and when the teacher ensemble is clearly stronger than single models.

**When it hurts:** when the teacher's neutral precision is low, because pseudo-labels then reinforce errors on exactly the class that drives macro-F1. Gain expectation is about +0 to +1.5 points; this is an inference, not sourced.

An alternative low-risk use of test.csv is domain-adaptive MLM pretraining: continue masked-LM training on train+test text for 1–3 epochs, LR about 5e-5. This needs no labels and is allowed. It is a known technique ("Don't Stop Pretraining", Gururangan et al. 2020, [arXiv 2004.10964](https://arxiv.org/abs/2004.10964), not re-fetched), and is particularly sensible for Darija/Arabizi spelling variation.

### Gaps
- No study found on pseudo-labeling specifically for Arabic, Darija or code-switched sentiment, or at about 4k labels.

---

## 7. Label noise handling

### Takeaway
Expect substantial label noise around the neutral boundary: comparable Darija Arabizi data shows κ≈0.22. Use confident-learning-style OOF analysis to *inspect* and *down-weight* suspected errors rather than delete them blindly. Prefer noise-robust training tweaks (label smoothing, soft targets from ensembles, EMA), because the test labels likely share the same noise.

### Cited Findings
- Confident Learning (Northcutt et al., JAIR 2021) estimates the joint distribution of noisy and true labels from out-of-sample predicted probabilities and per-class thresholds. It found label errors in benchmark datasets and improved sentiment classification on Amazon Reviews text. It is implemented in the open-source `cleanlab`. The size of the sentiment gain was not retrieved. — [arXiv 1911.00068](https://arxiv.org/abs/1911.00068v4)
- Darija Arabizi 3-class re-annotation agreement: Po=0.589, κ=0.219, with most disagreement on negative–neutral. — [Krajanowski thesis (fetched)](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf)
- Reweighting or focal modulation may amplify noise and harm macro-F1 by over-emphasising ambiguous examples. — [arXiv 2510.10025](https://arxiv.org/html/2510.10025v2)

### Inferences
**Recipe**
1. Get OOF probabilities from the K-fold ensemble.
2. Run `cleanlab.filter.find_label_issues(labels, oof_probs, filter_by='prune_by_noise_rate')`.
3. Manually review the top-ranked issues if feasible. With about 4.4k rows, the top 100–200 can be reviewed quickly.
4. Then do one of the following and compare via CV on the *unchanged* labels:
   - (a) drop the most confident 1–3% of flagged errors from *training only*;
   - (b) down-weight them (sample weight 0.3–0.5);
   - (c) replace their targets with soft OOF probabilities (knowledge-distillation style).
5. Never clean validation folds, or the CV score becomes optimistic and diverges from leaderboard behaviour.
6. Use label smoothing (0.1) as a cheap, global noise-robustness tweak.
7. Watch for duplicate or near-duplicate reviews with conflicting labels. Dedupe by normalized text and use the majority label, and use `GroupKFold` on duplicates to avoid leakage.

### Gaps
- No quantified results found for confident learning or noise-robust losses on Arabic, Darija or code-switched sentiment.
- Whether the target archive's labels are noisy is unknown. This should be measured with OOF and cleanlab on the actual data.
