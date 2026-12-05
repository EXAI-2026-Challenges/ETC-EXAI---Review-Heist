# Pretrained text encoders for Algerian Darija + Arabizi + French + MSA + English code-switched sentiment

Scope: which encoder checkpoints to fine-tune on about 4,400 short mixed-language restaurant reviews (3-class, macro-F1), on a 12 GB GPU, running locally.

## Q1. Reported benchmark results on dialectal Arabic, Maghrebi, Arabizi and code-switched sentiment

### Takeaway
On Algerian data, DziriBERT and MARBERT are tied on Arabic-script tweets (Twifil sentiment macro-F1 80.0 vs 79.9). DziriBERT is clearly ahead on Latin-script Arabizi (Narabizi sentiment macro-F1 61.2 vs 55.5), and XLM-R-base falls apart there (32.2). On AfriSenti Algerian (arq), the Twitter-adapted XLM-T beats plain XLM-R base and large. On Moroccan Arabizi, a dialect-specific Arabizi model (DarijaBERT-arabizi) beats MARBERTv2, mBERT and XLM-R by 7 to 18 macro-F1 points.

### Cited Findings

**DziriBERT paper (Abdaoui et al., arXiv 2109.12346). 10 seeds; accuracy and macro P/R/F1.**
- Twifil sentiment (Algerian tweets, 9,437 items, 3 classes, mostly Arabic script), macro-F1: mBERT 73.8, XLM-R(-base) 79.5, AraBERT 73.2, QARiB 78.2, CAMeLBERT-da 74.6, CAMeLBERT-mix 72.2 (acc 77.7), MARBERT 79.9 (acc 80.6), DziriBERT 80.0 (acc 80.5) — [DziriBERT paper](https://arxiv.org/abs/2109.12346)
- Twifil emotion (10 classes), macro-F1: mBERT 26.0, XLM-R 26.1, AraBERT 30.3, QARiB 39.2, CAMeLBERT-da 34.6, CAMeLBERT-mix 38.2, MARBERT 39.1, DziriBERT 40.1 — [DziriBERT paper](https://arxiv.org/abs/2109.12346)
- Narabizi sentiment (Algerian, Latin-script Arabizi only, 1,279 sentences, 4 classes), macro-F1 (accuracy in parentheses): mBERT 49.3 (52.6), **XLM-R 32.2 (41.9)**, AraBERT 46.0, QARiB 52.9, CAMeLBERT-da 35.5, CAMeLBERT-mix 48.3, MARBERT 55.5 (58.0), **DziriBERT 61.2 (63.5)** — [DziriBERT paper](https://arxiv.org/abs/2109.12346)
- Narabizi topic (5 classes), macro-F1: DziriBERT 54.8, compared with 31.0 or lower for every other model (MARBERT 31.0, mBERT 30.8, XLM-R 21.4) — [DziriBERT paper](https://arxiv.org/abs/2109.12346)
- The authors' error analysis found DziriBERT fails more often than MARBERT on Twifil entries that are not in Algerian Arabic, i.e. MSA or other dialects — [DziriBERT paper](https://arxiv.org/abs/2109.12346)

**DZAIR (algerian-nlp/DZAIR, 2026, RTD/ELECTRA-style encoder trained from scratch). Model-card results, 10-seed mean, accuracy / F1, compared with DziriBERT. These are the authors' own numbers, not an independent benchmark.**
- Narabizi sentiment: DZAIR 65.52 / 59.61, DziriBERT 63.22 / 56.58
- Ranim sentiment (forum Arabic): DZAIR 96.33 / 95.94, DziriBERT 94.30 / 93.73
- Twifil sentiment: DZAIR 78.94 / 78.34, DziriBERT 79.62 / 79.03
- Algerian social sentiment (92 test items): DZAIR 87.72 / 86.80, DziriBERT 90.11 / 89.43
- Narabizi topic: DZAIR 49.65 / 38.68, DziriBERT 63.57 / 58.41
- Source for all five rows: [DZAIR model card](https://huggingface.co/algerian-nlp/DZAIR)

**AfriSenti (Muhammad et al. 2023, arXiv 2302.08956). Monolingual baselines, 5-run average.**
- Algerian Arabic (arq) has 1,652 train / 415 dev / 959 test tweets. Moroccan Darija (ary) has 5,584 / 1,216 / 2,962 and is written in both Arabic and Latin script — [AfriSenti paper](https://arxiv.org/abs/2302.08956)
- arq scores: AfriBERTa-large 47.7, XLM-R-base 65.9, AfroXLMR-base 65.5, mDeBERTaV3-base 65.7, **XLM-T-base 69.5**, XLM-R-large 63.9, AfroXLMR-large 68.3 — [AfriSenti paper](https://arxiv.org/abs/2302.08956)
- ary scores: AfriBERTa 44.1, XLM-R-base 50.9, AfroXLMR-base 52.4, mDeBERTaV3 55.0, **XLM-T 58.3**, XLM-R-large 57.7, AfroXLMR-large 56.6 — [AfriSenti paper](https://arxiv.org/abs/2302.08956)
- Metric caveat: the Table 7 caption says "Accuracy scores", but the body text describes the gaps as "F1 points". The metric is ambiguous; the SemEval task officially used weighted F1 — [AfriSenti paper](https://arxiv.org/abs/2302.08956); [SemEval-2023 Task 12 overview](https://arxiv.org/abs/2304.06845)
- The authors attribute XLM-T's lead on arq, ary and pt-MZ to Twitter-domain pretraining. They note that scaling helps less for XLM-R-large because it was not pretrained on many African languages — [AfriSenti paper](https://arxiv.org/abs/2302.08956)

**SemEval-2023 Task 12, Algerian track (official metric: weighted F1).**
- The top arq system scored about 69.99 — [SemEval-2023 Task 12 overview](https://arxiv.org/pdf/2304.06845), as reported in search snippets and not verified against the table.
- A MARBERT plus lexical-filtering system reached F1 70%, ranked 9th of 30 — [SemEval 2023 team paper](https://aclanthology.org/2023.semeval-1.71.pdf) (via search snippet)
- One team found DziriBERT gave its best F1 on both Algerian and Moroccan tracks (ranked 19th of 30 on arq) — [SemEval team papers](https://aclanthology.org/2023.semeval-1.38.pdf) (via search snippet; exact team attribution not verified)
- UMUTeam's ensemble scored weighted F1 68.52 on arq — [SemEval 2023 paper](https://aclweb.org/anthology/2023.semeval-1.315.pdf) (via search snippet)

**Moroccan Darija Arabizi sentiment (Krajanowski, Leiden BSc thesis, 2025-26).**
- Data: 2,788 Arabizi YouTube comments from the MYC corpus, re-annotated into 3 classes. 5 seeds × 5 folds, paired bootstrap tests — [Thesis](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf)
- Best macro-F1 per model: DarijaBERT-arabizi 0.560±0.008, DarijaBERT-mix 0.543, MARBERTv2 0.481, mBERT 0.466, **XLM-R 0.428** (0.380 at lr 3e-5; the author describes XLM-R as collapsing at higher learning rates) — [Thesis](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf)
- The author's conclusion is that performance is driven "by pretraining and tokenizer fit, not model size" — [Thesis](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf)

**Moroccan dialect, 11 datasets, 14 Arabic models (Qarah & Alsanoosy, ETASR 2025).**
- MARBERTv2 had the highest average F1 (83.47), with DarijaBERT-mix second (83.38). The tasks include sentiment and offensive-language detection — [ETASR paper](https://www.etasr.com/index.php/ETASR/article/view/10331). Per-dataset numbers were not available in the abstract.

**ORCA benchmark (Elmadany et al., ACL Findings 2023). MSA and dialectal Arabic; sentiment F1 shown.**
- MARBERTv2 80.83, AraELECTRA 80.86 (best), AraBERTv2 80.50, QARiB 80.33, CAMeLBERT-mix 79.51, MARBERT 79.08, ARBERTv2 78.60, ARBERT 77.78, CAMeLBERT-da 77.80, mBERT 78.99, XLM-R 77.21 — [ORCA paper](https://arxiv.org/abs/2212.10758)
- Overall ORCA score: ARBERTv2 74.04 (1st), ARBERT 73.45, MARBERTv2 72.95, AraBERTv2 72.94, XLM-R 68.88. MARBERTv2 has the best dialect-subset average (74.62) — [ORCA paper](https://arxiv.org/abs/2212.10758)

**Tunisian.**
- TunBERT reports macro-F1 76.45 on TEC (AraBERT 72.57) — [TunBERT paper](https://arxiv.org/abs/2111.13138) (via search snippet). No head-to-head comparison with XLM-R on TUNIZI was found.

### Inferences
- MARBERT/MARBERTv2 and DziriBERT are effectively tied on Arabic-script Algerian sentiment (about 80 macro-F1 on Twifil). DziriBERT's advantage is concentrated in Latin-script Arabizi (+5.7 F1 over MARBERT, +29 over XLM-R-base on Narabizi).
- XLM-R-base is competitive on Arabic-script Algerian tweets (79.5 on Twifil) but very weak on pure Arabizi (32.2 on Narabizi; 0.43 on Moroccan Arabizi). Its strength on code-switched text cannot be assumed.
- The Twitter-domain adapted XLM-T beats plain XLM-R (both base and large) and AfroXLMR-large on AfriSenti arq/ary. This suggests domain adaptation matters more than scale for short, informal text.
- The Narabizi and Moroccan Arabizi test sets are small (143 and about 560 items per fold), so differences of 2-3 points are within noise.

### Gaps
- No published benchmark covers the user's exact mix (Algerian Darija + Arabizi + French + MSA + English in restaurant reviews). No paper reports multilingual-e5, LaBSE, mDeBERTa or mmBERT on Algerian Arabizi sentiment.
- I could not verify per-team AfriSenti arq scores, or the official SemEval arq ranking table, beyond search snippets.
- No per-dataset numbers from the ETASR Moroccan study (it did include SaudiBERT and DziriBERT in its reference list, but which of them were evaluated could not be confirmed).
- No results found for the Toughrai et al. ArabicNLP 2025 "Modeling North African Dialects from Standard Languages" models (Arabic+French+synthetic code-switching pretraining) — [ACL Anthology](https://aclanthology.org/2025.arabicnlp-main.30). The PDF fetch failed, so its tables and model IDs are unknown.
- I did not retrieve the original DarijaBERT paper's (Gaanoun et al., IJDSA 2023/24) sentiment table — [Springer](https://link.springer.com/10.1007/s41060-023-00498-2).
- No NADI or MSDA numbers were collected in this session.

## Q2. Arabizi vs Arabic script vs French handling (tokenizer coverage)

### Takeaway
Arabizi support comes from pretraining on Latin-script dialect text, as in DziriBERT, DarijaBERT-arabizi/mix and DZAIR. Their tokenizers keep Arabizi digit-letters like 3, 7 and 9 inside word pieces, while MARBERTv2, mBERT and XLM-R shatter them. For French, only multilingual models (XLM-R, mDeBERTa, mE5, LaBSE, mmBERT, XLM-T) have real coverage. Among Arabic-only models, only those trained on Maghrebi social media saw any French code-switching.

### Cited Findings
- DziriBERT was pretrained on about 1.1M Algerian tweets (20M tokens, ~150 MB) "written either using Arabic or Latin characters", with a 50k WordPiece vocabulary — [DziriBERT paper](https://arxiv.org/abs/2109.12346)
- DZAIR was pretrained on 19.2M rows (1.31B tokens): about 77% Arabic script, 12% Latin Arabizi, 11% mixed. Its card explicitly targets "Arabic script, Latin Arabizi, and French code-switching". The tokenizer is a 48k SentencePiece Unigram with digit splitting and byte fallback. The card advises lowercasing Latin text and keeping the Arabizi digits 3, 7 and 9 — [DZAIR card](https://huggingface.co/algerian-nlp/DZAIR)
- DarijaBERT-arabizi was pretrained on about 4.6M Latin-script Darija sequences from YouTube comments, using a BERT-base architecture without NSP — [DarijaBERT-arabizi card](https://huggingface.co/SI2M-Lab/DarijaBERT-arabizi)
- Tokenizer fertility on Moroccan Arabizi (subwords per word): DarijaBERT-arabizi 1.44, DarijaBERT-mix 1.51, XLM-R 2.16, mBERT 2.32, MARBERTv2 2.63. Example: "wa3er bezzaf hadchi" becomes 4 tokens with DarijaBERT-arabizi, 9 with MARBERTv2 and 8 with XLM-R — [Thesis](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf)
- Vocabulary sizes from the thesis: DarijaBERT-arabizi 110k, DarijaBERT-mix 160k, MARBERTv2 100k, mBERT 119.5k, XLM-R 250k — [Thesis](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf)
- Vocabulary sizes from the DziriBERT paper: mBERT 106k, XLM-R 250k, AraBERT 64k, QARiB 64k, CAMeLBERT 30k, MARBERT 100k, DziriBERT 50k — [DziriBERT paper](https://arxiv.org/abs/2109.12346)
- The DarijaBERT authors argue that MARBERT's representation of Moroccan dialect is limited because it is spread over many dialects — [DarijaBERT paper](https://link.springer.com/10.1007/s41060-023-00498-2) (via search snippet)
- AfriSenti notes that Algerian and Moroccan users write in both Latin and Arabic script, with frequent code-switching — [AfriSenti paper](https://arxiv.org/abs/2302.08956)
- mmBERT (2025, ModernBERT architecture) was pretrained on 3T tokens covering 1,833 languages from FineWeb2. It uses the Gemma 2 tokenizer and supports 8,192-token context. The authors claim it is the first significant improvement over XLM-R for massively multilingual encoders — [mmBERT paper](https://arxiv.org/abs/2509.06888); [mmBERT-base card](https://huggingface.co/jhu-clsp/mmBERT-base)
- The 2025 ArabicNLP paper by Toughrai et al. pretrains North African BERTs on normalized Arabic+French (plus synthetic code-switching) data in a simplified Latin script. It reports competitive dialect performance without any dialect pretraining data — [ACL Anthology](https://aclanthology.org/2025.arabicnlp-main.30)

### Inferences
- For text that mixes Arabic-script Darija, Arabizi and French, Algerian-specific models (DziriBERT, DZAIR) are the only ones whose pretraining matches all three. DziriBERT's tweets are Algerian and contain Latin script, but its French coverage is incidental. DZAIR explicitly lists French code-switching.
- On the Arabic-only vs multilingual question, the evidence points against the plain multilingual option. XLM-R is not better than dialect models even on Arabizi, where its Latin-script advantage should show up. It loses by 29 F1 on Narabizi and 13 F1 on Moroccan Arabizi. It does stay competitive on Arabic-script tweets.
- A model with a tweet or social-media domain prior (DziriBERT, MARBERTv2, XLM-T) is likely more useful than scale. Pure French or English segments in reviews will favour multilingual models, so an ensemble of DziriBERT and XLM-T is a reasonable hedge. This is an inference, not a measured result.

### Gaps
- No measured tokenizer fertility on Algerian (vs Moroccan) Arabizi or French segments for DziriBERT, DZAIR, mE5 or mmBERT.
- No published evaluation of mmBERT, multilingual-e5 or LaBSE on any Maghrebi task.

## Q3. Models pretrained on tweets or sentiment data (strong starting points)

### Takeaway
Twitter-pretrained models are DziriBERT (Algerian tweets), MARBERT/MARBERTv2 (about 1B Arabic tweets), QARiB, AraBERT-twitter and XLM-T (198M multilingual tweets). The only off-the-shelf multilingual 3-class sentiment head covering Arabic and French is cardiffnlp/twitter-xlm-roberta-base-sentiment. alger-ia/dziribert_sentiment is an Algerian sentiment fine-tune.

### Cited Findings
- cardiffnlp/twitter-xlm-roberta-base-sentiment: XLM-R-base further trained on about 198M tweets, then fine-tuned for 3-class sentiment (negative/neutral/positive) in Arabic, English, French, German, Hindi, Italian, Spanish and Portuguese. The card reports no metrics — [model card](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment); [XLM-T paper](https://arxiv.org/abs/2104.12250)
- XLM-T was the best model of 270M parameters or less on AfriSenti, and particularly strong on arq and ary — [AfriSenti paper](https://arxiv.org/abs/2302.08956)
- MARBERTv2 is described as pretrained on about 1B Arabic tweets including dialects — [Thesis](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf); the DziriBERT paper notes MARBERT used 128 GB of text — [DziriBERT paper](https://arxiv.org/abs/2109.12346)
- alger-ia/dziribert_sentiment exists as a fine-tuned sentiment version of DziriBERT — [model card](https://huggingface.co/alger-ia/dziribert_sentiment)
- In ORCA sentiment, Twitter/dialect-oriented MARBERTv2 (80.83) and AraBERT-twitter (79.56) are near the top. The best is AraELECTRA at 80.86 — [ORCA paper](https://arxiv.org/abs/2212.10758)

### Inferences
- With about 4.4k labels, starting from a sentiment-tuned head can speed convergence and help the neutral class. Candidates are twitter-xlm-roberta-base-sentiment, which can be used zero-shot as a baseline, and dziribert_sentiment. Check the label set and order of dziribert_sentiment before reusing its head.

### Gaps
- I did not retrieve the label schema and training data of alger-ia/dziribert_sentiment, or any reported scores for it.
- No zero-shot score of twitter-xlm-roberta-base-sentiment on Algerian data was found.

## Q4. Size, 12 GB GPU fit, and exact Hugging Face IDs

### Takeaway
Every base-size candidate (about 85M to 310M parameters) fine-tunes comfortably on 12 GB at max_len 128-256. The 560M "large" models (XLM-R-large, AfroXLMR-large, multilingual-e5-large) also fit with fp16/bf16, a batch of about 8-16 at len 128, and gradient checkpointing or accumulation if needed.

### Comparison table

| Model (HF ID) | Params | Pretraining / scripts | Key reported Maghrebi/dialect sentiment result | Notes |
|---|---|---|---|---|
| `alger-ia/dziribert` | 124M (vocab 50k) [paper](https://arxiv.org/abs/2109.12346) | 1.1M Algerian tweets, Arabic + Latin | Twifil sent. F1 80.0; Narabizi sent. F1 61.2 [paper](https://arxiv.org/abs/2109.12346) | Best evidence for Algerian Arabizi |
| `algerian-nlp/DZAIR` | 105M released (68M backbone) [card](https://huggingface.co/algerian-nlp/DZAIR) | 1.31B tokens Algerian; 77% Arabic / 12% Arabizi / 11% mixed; French code-switching | Narabizi sent. F1 59.61 vs DziriBERT 56.58; Twifil 78.34 vs 79.03 (authors' own runs) [card](https://huggingface.co/algerian-nlp/DZAIR) | 2026; loads with DebertaV2Tokenizer; data licensing caveats |
| `UBC-NLP/MARBERTv2` | 163M [ORCA](https://arxiv.org/abs/2212.10758) | ~1B Arabic tweets, mostly Arabic script | ORCA sentiment 80.83; best Moroccan 11-dataset avg 83.47 [ETASR](https://www.etasr.com/index.php/ETASR/article/view/10331) | Weak on Arabizi (fertility 2.63) |
| `UBC-NLP/MARBERT` | 163M | Arabic tweets | Twifil F1 79.9; Narabizi 55.5 [paper](https://arxiv.org/abs/2109.12346) | |
| `UBC-NLP/ARBERTv2` / `UBC-NLP/ARBERT` | 163M | MSA-heavy | ORCA sentiment 78.60 / 77.78 | Top ORCA overall, but MSA-oriented |
| `CAMeL-Lab/bert-base-arabic-camelbert-mix` / `...-da` | 108-110M | MSA+DA+CA / DA | Twifil 72.2 / 74.6; Narabizi 48.3 / 35.5 [paper](https://arxiv.org/abs/2109.12346) | Weak on Algerian |
| `aubmindlab/bert-base-arabertv02` (and `-twitter`) | 135M | MSA (+tweets for -twitter) | Twifil 73.2 (v1-era AraBERT); ORCA sentiment 80.50 / 79.56 | Weak on Arabizi |
| `QCRI/bert-base-qarib` | 135M | Arabic tweets | Twifil 78.2; Narabizi 52.9 | |
| `SI2M-Lab/DarijaBERT`, `SI2M-Lab/DarijaBERT-arabizi`, `SI2M-Lab/DarijaBERT-mix` | ~170-209M (arabizi 170.5M, mix 208.9M) [thesis](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf) | Moroccan Darija; arabizi variant from 4.6M Latin YouTube sequences | Moroccan Arabizi 3-class macro-F1 0.560 / 0.543 (best) | Moroccan, not Algerian, but lexically close |
| TunBERT (iCompass; released via NVIDIA NeMo) | BERT-base | Tunisian | TEC macro-F1 76.45 [paper](https://arxiv.org/abs/2111.13138) | Exact HF ID not verified |
| `FacebookAI/xlm-roberta-base` | 278M [DziriBERT paper](https://arxiv.org/abs/2109.12346) | 100 languages, CC-100 | Twifil 79.5; Narabizi 32.2; AfriSenti arq 65.9 | Unstable at high LR on Arabizi |
| `FacebookAI/xlm-roberta-large` | ~560M | same | AfriSenti arq 63.9, ary 57.7 [AfriSenti](https://arxiv.org/abs/2302.08956) | No gain over base on arq |
| `cardiffnlp/twitter-xlm-roberta-base` (+ `-sentiment`) | ~278M | XLM-R + 198M tweets | AfriSenti arq 69.5, ary 58.3 (best ≤270M) | Ready 3-class head incl. Arabic and French |
| `Davlan/afro-xlmr-base` / `Davlan/afro-xlmr-large` | 270M / 560M | XLM-R adapted to African languages | arq 65.5 / 68.3; ary 52.4 / 56.6 | |
| `microsoft/mdeberta-v3-base` | ~280M | 100 languages, CC-100 | arq 65.7, ary 55.0 | |
| `intfloat/multilingual-e5-base` / `-large` | ~278M / ~560M | XLM-R + contrastive | No Maghrebi result found | |
| `sentence-transformers/LaBSE` | ~471M | 109 languages | No Maghrebi result found (Masakhane team found it best for some non-Arabic tracks) [paper](https://arxiv.org/pdf/2304.06459) | |
| `google-bert/bert-base-multilingual-cased` | 167-178M | Wikipedia, 104 languages | Twifil 73.8; Narabizi 49.3; Moroccan Arabizi 0.466 | |
| `aubmindlab/araelectra-base-discriminator` | 135M [ORCA](https://arxiv.org/abs/2212.10758) | MSA | ORCA sentiment 80.86 (best) | Not tested on Maghrebi |
| SaudiBERT (`faisalq/SaudiBERT`) | BERT-base | Saudi tweets | No Maghrebi result found | Gulf dialect; unlikely fit |
| `jhu-clsp/mmBERT-base` / `-small` | 307M (110M non-embedding) / 140M [card](https://huggingface.co/jhu-clsp/mmBERT-base) | 3T tokens, 1,833 languages, ModernBERT, 8k context | No Maghrebi result found | Newest multilingual encoder (ICML 2026) |

### Cited Findings
- Parameter counts from the DziriBERT paper: mBERT 167M, XLM-R 278M, AraBERT/QARiB 135M, CAMeLBERT 110M, MARBERT 163M, DziriBERT 124M — [DziriBERT paper](https://arxiv.org/abs/2109.12346)
- Parameter counts from the thesis: DarijaBERT-arabizi 170.5M, DarijaBERT-mix 208.9M, MARBERTv2 162.8M, mBERT 177.9M, XLM-R 278.0M. All share an ~86M 12-layer encoder and differ only in embedding/vocabulary size — [Thesis](https://theses.liacs.nl/pdf/2025-2026-KrajanowskiJJakub.pdf)
- mmBERT-small has 140M parameters and mmBERT-base 307M — [mmBERT card](https://huggingface.co/jhu-clsp/mmBERT-base)
- DZAIR: 105.3M parameters released, 512-token context, FP16 and ONNX INT8 builds available — [DZAIR card](https://huggingface.co/algerian-nlp/DZAIR)

### Inferences
- Ranked shortlist for fine-tuning on ~4.4k mixed Algerian reviews (3-class macro-F1):
  1. **`alger-ia/dziribert`**: strongest published Algerian results across both scripts, small (124M), and fast to iterate.
  2. **`cardiffnlp/twitter-xlm-roberta-base-sentiment`** (or the `twitter-xlm-roberta-base` backbone): best measured on AfriSenti arq, handles French and English natively, and has a ready 3-class sentiment head.
  3. **`UBC-NLP/MARBERTv2`**: ties DziriBERT on Arabic-script Algerian and leads Moroccan multi-dataset averages. Weaker on Arabizi.
  4. **`algerian-nlp/DZAIR`**: newest Algerian encoder with explicit Arabizi and French code-switching coverage. Its only results are from the authors and it is mixed vs DziriBERT; worth one run.
  5. **`SI2M-Lab/DarijaBERT-mix`**: best on Moroccan mixed/Arabizi data, so it may transfer to Algerian Arabizi.
  6. Optional larger or newer options: `Davlan/afro-xlmr-large` (568M class, fits 12 GB with fp16) and `jhu-clsp/mmBERT-base`, which has no Maghrebi evidence yet.
- Deprioritize CAMeLBERT, plain AraBERT, ARBERT, SaudiBERT and plain XLM-R-base/large for Arabizi-heavy data, based on the Narabizi and Moroccan-Arabizi results.
- An ensemble or logit average of a dialect model (DziriBERT) and a multilingual Twitter model (XLM-T) is a cheap way to cover both Arabizi and French/English segments.
- 12 GB fit is an estimate, not a measured result. Base models (≤310M) at len 256 with batch 16-32 in fp16 are routine. 560M models at len 128-256 need batch 8 or smaller, or gradient checkpointing.

### Gaps
- Exact parameter counts for multilingual-e5-base/large, LaBSE, mDeBERTa-v3-base, AfroXLMR-large, AraELECTRA and SaudiBERT were not verified against their model cards this session. The values above marked "~" are approximate.
- The HF IDs for TunBERT and SaudiBERT were not verified this session. Treat `faisalq/SaudiBERT` as unconfirmed.
- No measured GPU memory figures; the 12 GB fit is an inference.
