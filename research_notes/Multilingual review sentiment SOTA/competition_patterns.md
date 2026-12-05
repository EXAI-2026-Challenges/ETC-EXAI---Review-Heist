# Winning patterns in Arabic-dialect / Maghrebi / code-switched sentiment competitions

Context for the reader: our task has about 4,400 short restaurant reviews in EN, FR, MSA and Algerian Darija (Arabic script plus Arabizi with the digits 3/7/9). It has 3 classes, neutral is the smallest, and the metric is macro-F1. No external data is allowed. In each section, [EXT] marks tricks that depend on external data or external models trained on other labeled data.

## Q1. Top solutions per competition (data, metric, winner, score, tricks)

### Takeaway
Fine-tuned dialect-matched BERT encoders won every recent Arabic or Maghrebi sentiment task. For Algerian that means DziriBERT; for Moroccan, DarijaBERT or mDeBERTa; for Arabic dialects, MARBERT. They were usually combined by k-fold or multi-model logit averaging. Winning scores on small 3-class dialect sets fall between about 0.65 and 0.81 F1. Margins between the top 5 teams are often 1 to 3 points, so seed and fold variance matters as much as the choice of model.

### Cited Findings

**SemEval-2023 Task 12 AfriSenti, Algerian (arq) and Moroccan Darija (ary) tracks**
- Data sizes (train/dev/test): arq 1,652 / 415 / 959; ary 5,584 / 1,216 / 2,962. Both are 3-class tweets. ary is in Arabic and Latin script. The metric is weighted F1, not macro. — [AfriSenti overview, arXiv 2304.06845](https://arxiv.org/pdf/2304.06845)
- Task A best scores: arq **74.20** (NLP-LISAC); ary **64.83** (NLNDE). The AfroXLMR-large baseline scored arq 68.30 and ary 56.60. Other arq scores: king001 73.00, PALI 72.62, UM6P 72.02. Other ary scores: mitchelldehaven 63.54, NLP-LISAC 62.11, ABCD 61.54. — [AfriSenti overview Table 3](https://arxiv.org/pdf/2304.06845)
- NLP-LISAC won arq by fine-tuning **DziriBERT** with batch size 8, 4 epochs, LR 5e-5, Adam and plain cross-entropy. There was no ensemble and no class weighting. For Moroccan they used **mDeBERTa-v3-base**, which ranked about 3rd and beat DarijaBERT (about 0.51 F1). — [NLP-LISAC paper](https://aclanthology.org/2023.semeval-1.28.pdf)
- NLNDE, the overall winner (71.31 average weighted F1, first in 7 of 12 languages), used AfroXLMR-large. They added language-adaptive pretraining (LAPT) on Leipzig corpora [EXT] and then **task-adaptive pretraining (TAPT): continued MLM on the task's own training text**, followed by fine-tuning. — [AfriSenti overview](https://arxiv.org/pdf/2304.06845)
- Other top teams:
  - PALI (2nd) used weighted fusion of several PLMs, including TwHIN-BERT and mDeBERTa-v3.
  - UM6P (5th) combined MARBERT with an AfroXLMR model further pretrained with whole-word MLM [EXT corpora].
  - ABCD (10th) used a soft-voting ensemble of AfroXLMR, AfriBERTa and LaBSE.
  - GMNLP used dictionary and MT augmentation [EXT].
  - Masakhane-AfriSenti found DziriBERT best for arq and ary but still ranked only 19th on arq and 14th on ary.
  - Source: [AfriSenti overview](https://arxiv.org/pdf/2304.06845); [Masakhane-AfriSenti](https://arxiv.org/pdf/2304.06459)
- The non-ranked team "foul" got 70.36 on arq by combining a transformer with a sentiment lexicon. — [AfriSenti overview Table 3](https://arxiv.org/pdf/2304.06845)

**WANLP 2021 ArSarcasm-v2, Subtask 2 (sentiment)**
- Data: 12,548 training and 3,000 test tweets. Training labels are 4,621 negative, 5,747 neutral and 2,180 positive. Only 45 tweets are Maghrebi; most are MSA or Egyptian. The metric is F1-PN, the average F1 of the positive and negative classes, so neutral is ignored. There were 22 submissions. — [Overview, Abu Farha et al. 2021](https://aclanthology.org/2021.wanlp-1.36.pdf)
- Top teams:
  1. CS-UM6P, F1-PN 0.748 (3-class macro-F1 0.6625). Multi-task MARBERT with a separate attention layer and output head for each task, trained jointly on sarcasm and sentiment.
  2. DeepBlueAI, 0.7392. Ensemble of AraBERT and XLM-R.
  3. rematchka, 0.7321. Fine-tuned MARBERT.
  - Most teams used ensembles of BERT with other models.
  - Source: [Overview](https://aclanthology.org/2021.wanlp-1.36.pdf)
- 3-class macro-F1 was only about 0.66 even for the winner, a 0.08 to 0.09 gap below F1-PN, which reflects how hard the neutral class is. — [Overview Table 5](https://aclanthology.org/2021.wanlp-1.36.pdf)
- The 4th-place system (AraBERTv0.2-large) preprocessed by removing repeated characters, replacing URLs and mentions, and padding digits with spaces. It scored F1-PN 72.55 and macro-F1 65.31. — [Wadhawan 2021](https://ar5iv.labs.arxiv.org/html/2103.01679)

**NADI 2022, Subtask 2 (dialectal sentiment)**
- Data: **1,500 training, 500 dev and 3,000 test** tweets. Overall classes are positive 39%, negative 38% and neutral 24%. Dialects come from 10 Mashriq and Gulf countries, with no Maghrebi. The metric is F1-PN. External labeled data was prohibited, but 10M unlabeled tweets were allowed. — [NADI 2022 overview](https://ar5iv.labs.arxiv.org/html/2210.09582)
- Top teams:
  1. **rematchka, 75.16**. Ensemble of prompt-based, fine-tuned and multi-task models (MARBERT, AraBERT, AraGPT2) with added linguistic features.
  2. UniManc, 73.54. Further pretrained MARBERT on the allowed unlabeled tweets, which helped sentiment.
  3. BhamNLP, 73.46.
  - The MARBERT baseline scored 72.36, so the winner beat a plain fine-tune by only about 3 points.
  - Source: [NADI 2022 overview](https://ar5iv.labs.arxiv.org/html/2210.09582)

**AHaSIS 2025 (RANLP): 3-class hotel-review sentiment in Saudi dialect and Moroccan Darija** (the closest domain to ours: short reviews)
- Data: 860 training and 216 test entries, from 538 reviews translated into each of 2 dialects. Classes are roughly balanced. The leaderboard uses micro-F1. — [AHaSIS overview, arXiv 2511.13335](https://arxiv.org/html/2511.13335v1)
- Top systems:
  1. **iWAN-NLP, 0.81**. Ensemble of **MARBERTv2, SaudiBERT and DarijaBERT**, each trained with **stratified 5-fold CV** and logits averaged across folds and models. Also used label smoothing, mixed precision, early stopping and LR warmup.
  2. ISHFMG_TUN, 0.79. AraBERTv02 with **frozen lower layers, class weighting** and tuned dropout and LR. No external data.
  3. LBY, 0.79. Compared 6 Arabic models; MARBERTv2 was best, and careful tuning beat ensembling.
  - Source: [AHaSIS overview](https://arxiv.org/html/2511.13335v1)
- Other approaches and scores:
  - LahjaVision 0.77: QARiB with focal loss and dialect normalization.
  - AraNLP 0.76: AraELECTRA plus TF-IDF features.
  - GPT-4o few-shot with kNN-retrieved examples 0.76; another team's GPT-4o few-shot 0.69; Gemini zero/few-shot 0.736.
  - SetFit with 64 examples per class 0.73.
  - LLM prompting fell below fine-tuned encoders.
  - Source: [AHaSIS overview](https://arxiv.org/html/2511.13335v1)

**Zindi AI4D iCompass: Tunisian Arabizi (TUNIZI) sentiment, 2020-21**
- TUNIZI has more than 9k Tunisian sentences, Arabizi only. Translating the data to English was banned by the rules. — [Zindi competition page](https://zindi.africa/competitions/ai4d-icompass-social-media-sentiment-analysis-for-tunisian-arabizi)
- The 2nd-place solution used stacking on out-of-fold predictions from 5-fold stratified models, with a logistic regression and LightGBM meta-learner at 0.5/0.5 weights. Per-model CV scores:
  - arabertv02 on Arabizi-to-Arabic-script transliterated text: 0.809
  - bert-base-uncased: 0.805
  - fastText + LightGBM: 0.802
  - SentencePiece/word2vec LSTM: 0.799
  - **TF-IDF + MultinomialNB: 0.795**
  - CatBoost: 0.789
  - Source: [ktrw1011 GitHub](https://github.com/ktrw1011/sentiment-analysis-for-tunisian-arabizi)
- The author noted that the transliteration was poor quality but still matched or beat the original-text BERT. The final submission scored 0.804; a different candidate submission would have scored 0.842, so submission selection mattered. — [Zindi discussion](https://zindi.world/competitions/ai4d-icompass-social-media-sentiment-analysis-for-tunisian-arabizi/discussions/6495); [GitHub](https://github.com/ktrw1011/sentiment-analysis-for-tunisian-arabizi)

**SemEval-2020 Task 9 SentiMix: code-mixed Hinglish and Spanglish, 3-class**
- Data: Hinglish has 14k training, 3k dev and 3k test tweets, about 37.5% neutral. Spanglish has 12k / 3k / 3.8k, with 56% positive and 16% negative. The metric is weighted F1. — [Overview, Patwa et al.](https://ar5iv.labs.arxiv.org/html/2008.04277)
- Winners:
  - Hinglish: KK2018, **75.0**, using XLM-R with adversarial training.
  - Spanglish: XLP, **80.6**, using MT augmentation [EXT], cross-lingual XLM embeddings and a **weighted loss**.
  - The mBERT baseline scored about 65.5.
  - BERT-like models and ensembles dominated, and ensembles generally beat their parts. The 4th-place Hinglish team (Reed) combined BERT with a bag-of-words feedforward network.
  - Source: [Overview](https://ar5iv.labs.arxiv.org/html/2008.04277)

**SemEval-2017 Task 4 Arabic, Subtask A (older, pre-BERT)**
- NileTMRG won with AvgRec 0.583 and F1-PN 0.610, using a feature-based NB sentiment analyzer with a scored lexicon, trained on about 13k tweets. — [SemEval-2017 Task 4 overview](https://arxiv.org/pdf/1912.00741); [NileTMRG](https://arxiv.org/pdf/1710.08458)

**Algerian benchmarks (not competitions)**
- DziriBERT paper results (accuracy / macro-F1):
  - Twifil (9,437 tweets, mostly Arabic script, 3 classes): DziriBERT 80.5 / 80.0, MARBERT 80.6 / 79.9, XLM-R 79.9 / 79.5, mBERT 74.2 / 73.8, AraBERT 73.8 / 73.2.
  - Narabizi (1,279 Arabizi sentences, 4 classes): DziriBERT 63.5 / 61.2, MARBERT 58.0 / 55.5, XLM-R 41.9 / 32.2. XLM-R collapses on Arabizi.
  - Source: [DziriBERT, arXiv 2109.12346](https://ar5iv.labs.arxiv.org/html/2109.12346)

### Inferences
- Our data is mixed Algerian with an Arabizi share, so the evidence points to **DziriBERT** as the default backbone. MARBERT(v2) ties with it on Arabic-script Algerian, and mDeBERTa-v3 or XLM-R are worth trying for the EN/FR-heavy rows. An ensemble across these backbones, as iWAN-NLP did, is the most-copied winning pattern.
- TAPT (continued MLM on our own training and test text) is allowed, because it uses only the archive and test.csv. NLNDE and UniManc both found that this kind of in-domain continued pretraining helped.

### Gaps
- NADI 2020, 2021, 2023, 2024 and 2025 were dialect-ID, MT or diacritization tasks with no sentiment track. NADI 2022 is the only NADI edition with sentiment. This is from memory plus the NADI 2022 overview; I did not verify each year.
- I could not find the 1st-place Zindi TUNIZI write-up or the competition metric. The organizers never published the winners' write-ups.
- I found no Kaggle competition specifically on Arabic or Maghrebi review sentiment with public winning write-ups.
- I did not obtain the MSAC/MSDA/MAC Moroccan benchmark numbers. Search returned papers claiming that TF-IDF with SVM or NB reached 90 to 98% accuracy on unnamed Moroccan sets, which are unverified and likely easy, balanced sets.

## Q2. How strong are classic TF-IDF char n-gram + linear models vs transformers on small dialectal data?

### Takeaway
On accuracy they come close to transformers, often within about 1 to 2 points. On **macro-F1 with an imbalanced minority class they lose clearly**, by about 0.05 to 0.09, because they mostly win the majority class. They remain valuable as cheap, diverse ensemble members.

### Cited Findings
- Moroccan Darija Arabizi YouTube comments (2,788 items: 67% positive, 19.5% neutral, 13.7% negative; 5-fold CV over 5 seeds):

  | Model | Accuracy | Macro-F1 | F1 neutral | F1 negative |
  |---|---|---|---|---|
  | Char 3-5-gram TF-IDF + class-balanced LinearSVC | 0.649 | 0.471 | 0.338 | 0.292 |
  | DarijaBERT-arabizi | 0.654 | **0.560** | 0.458 | 0.445 |
  | MARBERTv2 | — | 0.481 | — | — |
  | mBERT | — | 0.466 | — | — |
  | XLM-R | — | 0.38-0.43 | — | — |

  The SVM had the best positive-class F1 (0.784), but its accuracy was "almost entirely from the majority class". — [Krajanowski, Leiden thesis 2026](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf)
- On TUNIZI Arabizi, TF-IDF + MultinomialNB scored 0.795 CV, against 0.809 for the best BERT. fastText + LightGBM scored 0.802. All were stacked together. — [ktrw1011 GitHub](https://github.com/ktrw1011/sentiment-analysis-for-tunisian-arabizi)
- In AHaSIS 2025, the only classical component was AraELECTRA combined with TF-IDF features (0.76 vs a 0.81 winner). No pure classical system was submitted. — [AHaSIS overview](https://arxiv.org/html/2511.13335v1)
- An OSACT 2022 paper reports that feature-based classification "can still compete with BERT models" in dialectal settings. I did not verify the numbers. — [OSACT 2022](https://aclanthology.org/2022.osact-1.5.pdf)
- In the pre-BERT era (SemEval-2017 Arabic), the winner was a feature and lexicon NB system with only 0.583 AvgRec. — [SemEval-2017 overview](https://arxiv.org/pdf/1912.00741)

### Inferences
- Use char n-gram TF-IDF (char_wb 2-5 plus word 1-2) with LR or LinearSVC as a fast baseline and stacking member. Do not expect it to win macro-F1 alone. Its value is diversity on Arabizi spelling variants such as 3/7/9 and vowel drops.
- Generic multilingual models are a risk on Arabizi: XLM-R collapsed on both Narabizi and the Darija Arabizi data. Use a tokenizer that has seen Arabizi (DziriBERT, DarijaBERT-arabizi), or add a char-n-gram model to the ensemble.

### Gaps
- I found no direct head-to-head on code-switched EN/FR/Darija restaurant reviews. The evidence is extrapolated from Arabizi tweets and comments.

## Q3. Patterns most relevant to ~4k examples and macro-F1 with a minority neutral class

### Takeaway
The patterns that transfer best are:
- k-fold training of 2 or 3 dialect-matched encoders with averaged logits, over multiple seeds
- class-weighted or focal loss, or tuned decision thresholds or biases for neutral
- TAPT on our own unlabeled text
- OOF stacking with a char-n-gram model

Data-augmentation tricks used by winners mostly depend on external data or MT models, which our rules forbid.

### Cited Findings
- **K-fold plus logit averaging across models** won AHaSIS (stratified 5-fold, three Arabic and dialect BERTs, label smoothing, warmup, early stopping). — [AHaSIS overview](https://arxiv.org/html/2511.13335v1)
- **Class weighting** was used by ISHFMG_TUN (AHaSIS 2nd) and the SentiMix Spanglish winner. **Focal loss** was used by LahjaVision. **Class-balanced SVM** was used in the Leiden baseline. — [AHaSIS](https://arxiv.org/html/2511.13335v1); [SentiMix overview](https://ar5iv.labs.arxiv.org/html/2008.04277); [Leiden thesis](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf)
- **Multi-task learning** (sarcasm plus sentiment) won ArSarcasm-v2 and was part of the NADI 2022 winner. It needs auxiliary labels, which we lack unless we derive them from our own data. — [WANLP 2021 overview](https://aclanthology.org/2021.wanlp-1.36.pdf); [NADI 2022](https://ar5iv.labs.arxiv.org/html/2210.09582)
- **TAPT / continued pretraining on in-task unlabeled text**:
  - NLNDE (AfriSenti winner) applied it to the task training text.
  - UniManc (NADI 2022, 2nd) applied it to allowed unlabeled tweets, which helped sentiment.
  - Source: [AfriSenti overview](https://arxiv.org/pdf/2304.06845); [NADI 2022](https://ar5iv.labs.arxiv.org/html/2210.09582)
- **OOF stacking** of BERTs with NB, fastText, LSTM and CatBoost was used on TUNIZI (Zindi 2nd). — [GitHub](https://github.com/ktrw1011/sentiment-analysis-for-tunisian-arabizi)
- **Transliterating Arabizi to Arabic script** was used on TUNIZI to feed arabertv02. It matched or beat the original text despite poor transliteration quality. — [GitHub](https://github.com/ktrw1011/sentiment-analysis-for-tunisian-arabizi)
- **Preprocessing:** normalize repeated characters, replace URLs, mentions and emails with placeholders, and separate digits from letters. Separating digits is harmful for Arabizi 3/7/9: DarijaBERT-arabizi keeps "3ndi" and "7es" intact, and that tokenizer fit drives its lead. — [Wadhawan 2021](https://ar5iv.labs.arxiv.org/html/2103.01679); [Leiden thesis](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf)
- **Seed and fold variance is real.** The Leiden thesis averages 5 seeds × 5 folds, with macro-F1 std of about 0.01 to 0.03. XLM-R collapses at higher LRs. The best Darija LR was 1e-5 to 2e-5. — [Leiden thesis](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf)
- **Submission selection risk.** On TUNIZI, 0.804 was chosen over a possible 0.842. — [Zindi discussion](https://zindi.world/competitions/ai4d-icompass-social-media-sentiment-analysis-for-tunisian-arabizi/discussions/6495)
- **The neutral class is the hardest everywhere:**
  - On ArSarcasm-v2, the winner scored F1-PN 0.748 but 3-class macro-F1 only 0.6625.
  - In the Leiden thesis, neutral F1 was 0.34 to 0.46 against 0.69 to 0.78 for positive.
  - Source: [WANLP overview](https://aclanthology.org/2021.wanlp-1.36.pdf); [Leiden thesis](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf)
- **Tricks that need external data or models [EXT] (banned for us):**
  - LAPT on Leipzig or web corpora (NLNDE, UM6P)
  - MT or dictionary augmentation (GMNLP, SentiMix XLP)
  - AraT5 or LM paraphrase augmentation (MARSAD AI, Israeli et al.)
  - external sentiment lexicons (foul, NileTMRG, MARSAD AI)
  - extra proverb or offensive-language corpora (BirLee, SalamBERT)
  - LLM few-shot prompting (MucAI, Lubbad)
  - Pretrained checkpoints such as DziriBERT and MARBERT are presumably allowed as models, not data, but check the rules.
  - Source: [AfriSenti overview](https://arxiv.org/pdf/2304.06845); [AHaSIS overview](https://arxiv.org/html/2511.13335v1); [SentiMix overview](https://ar5iv.labs.arxiv.org/html/2008.04277); [WANLP overview](https://aclanthology.org/2021.wanlp-1.36.pdf)

### Inferences
These steps are my own suggestions built from the patterns above.
- **Suggested recipe for our case:**
  1. Train stratified 5-fold models (DziriBERT, MARBERTv2, plus mDeBERTa-v3 or XLM-R for FR/EN rows) at LR 1e-5 to 3e-5 with 2 or 3 seeds each.
  2. Use class-weighted CE or focal loss and label smoothing.
  3. Run TAPT on archive plus test text.
  4. Add a char-n-gram TF-IDF LR/SVM.
  5. Stack OOF probabilities with LR.
  6. Tune per-class logit biases or thresholds on OOF predictions to maximize macro-F1, specifically to boost neutral recall.
- Use the competitions' own test data as unlabeled data for TAPT or pseudo-labeling, which matches NADI's allowed unlabeled pool. Confident test pseudo-labels fit within the "test.csv allowed" rule, but no winner write-up I found documented pseudo-labeling explicitly.
- Threshold or bias tuning for macro-F1 is standard Kaggle practice, but none of the cited write-ups document it explicitly. Treat it as an inference.

### Gaps
- I found no cited winning write-up that explicitly used pseudo-labeling or per-class threshold tuning for macro-F1 in these Arabic tasks.
- I found no evidence on rule-based Arabizi-to-Arabic transliteration for Algerian specifically; the TUNIZI transliteration evidence is Tunisian.
