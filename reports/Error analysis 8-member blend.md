# Error analysis: 8-member blend (OOF macro-F1 0.8122)

Data: out-of-fold predictions of the quick-run blend (TF-IDF, char TF-IDF, mmBERT ×3, XLM-R large ×3; equal weights) on all 4,094 training reviews and the fixed 5 folds, joined with the scraped `heist.db` metadata. Date: 2026-12-05. Every "nested" score below is honest: anything tuned was tuned on 4 folds and scored on the 5th.

## Where the 434 errors are (10.6% of reviews)

| | negative pred | neutral pred | positive pred |
|---|---|---|---|
| **negative true** | 1026 | 76 | 41 |
| **neutral true** | 88 | **263** | 98 |
| **positive true** | 36 | 95 | 2371 |

- **82% of errors involve neutral**, either as the true label or the prediction. Neutral F1 is 0.596; negative is 0.895 and positive 0.946.
- **Mixed reviews**, which praise one thing and criticise another ("mais", "but", "par contre", "sauf", "bsah", "لكن"), are 16% of the data but **35% of the errors** (23% error rate, against 8% for the rest). 32% of them are labelled neutral, against 7% of other reviews. Whether "bonne pizza mais service long" counts as positive or neutral depends on the annotator.
- **Arabic script is the weakest segment**: macro-F1 0.764, neutral F1 0.486. Arabizi is fine overall (0.837), but the confident model mistakes cluster there, e.g. "هايل بزاف" ("really great") predicted negative, and "Makach parking w t9il" / "Ghalta w ma tat3awadch" (both clearly negative) predicted positive.
- **Very short reviews** of 1–3 words have neutral F1 0.31. Their labels are inconsistent: "Pas mal" is labelled positive 3 times and neutral 3 times, "Good" is labelled neutral once, and "Bonne nourriture" is neutral once and positive once.

| segment | share of train | share of test | error % | macro-F1 | neutral F1 |
|---|---|---|---|---|---|
| French | 66% | 66% | 9.6 | 0.814 | 0.584 |
| Arabic script | 11% | 12% | 12.5 | **0.764** | **0.486** |
| English | 10% | 10% | 13.6 | 0.778 | 0.547 |
| Arabizi | 8% | 7% | 14.0 | 0.837 | 0.758 |
| Arabic + Latin mixed | 2% | 3% | 11.4 | 0.800 | 0.571 |

The test set has the same language mix but slightly more mixed reviews (18.5% against 16.3%), so the mixed-review weakness counts for a little more on the leaderboard.

## Label noise is real and sizeable

- The blend is ≥ 90% confident and wrong on 44 reviews. Reading them, **about 35 are mislabelled**, for example: "⭐⭐⭐⭐⭐ Superbe expérience ! Excellent restaurant…" is labelled neutral, "Super bon personnel agréable" negative, "مطعم رائع اعطيه خمسة نجوم" ("great restaurant, five stars") neutral, "Pizz'wich, a great one😍" negative, and "Viande mal cuite… je déconseille" positive. The 0.7–0.9 confidence band has more of the same. A rough estimate is that **2–4% of labels are wrong**.
- **Two places, `9931` and `D66B`** (74 reviews, from the `place:` tag in `heist.db`), are labelled neutral almost without exception (73 of 74), whatever the text says. Most are genuinely mixed, but they also include "Good", "Très bon restaurant… prix correct", "Prix trop chère et services nuls" and "I was disappointed". The blend gets 32% and 47% of them wrong.
- The test set was presumably labelled the same way, so part of the error can never be fixed. Noisy *training* labels still teach the models wrong patterns, though, and that part can be fixed.
- `rating` is empty for every review, and `card_sentiment` always equals the label, so the metadata carries no extra signal. The test set has only text anyway.

## What I tested (cheap, on CPU, all under the nested check)

| idea | result | verdict |
|---|---|---|
| Neutral bias, global | 0.8093 (−0.003) | no |
| Bias per segment (mixed wording / script) | 0.8080 / 0.8062 | no |
| Separate bias for reviews of ≤ 8 words | 0.8154 (+0.003) | probably noise (1 of 4 variants); don't use |
| Second-stage model on member probabilities + review traits (gradient boosting / LR) | 0.787–0.810 | no: worse than the plain blend |
| **Drop likely-mislabelled rows from training** (TF-IDF only, evaluated on the original labels) | noise flags fully leak-free: 0.728 → **0.734** (+0.006); flags from the stronger blend: 0.742–0.746 (+0.014–0.018, mild leak) | **yes**: the only idea that helped |

There is diversity left to use: on 92.6% of reviews either the XLM-R family or the TF-IDF family is right, against 89.4% for the blend. But every learned way of choosing between them overfits, so the gain has to come from better members, not cleverer blending.

## Recommendations, by expected gain per hour

1. **Retrain XLM-R large on cleaned labels (confident learning).** Flag training rows where an out-of-fold model confidently disagrees with the label (≥ 0.8). For each fold, flag using only models that never saw that fold. Drop the flagged rows from that fold's training part only, and score against the original labels. This needs a `--drop-ids` option in `finetune.py` (the counterpart of `--extra-train`) and one 5-fold XLM-R run (~35 min on 2× T4). Expected blend gain **+0.003–0.01**. TF-IDF and char TF-IDF can be retrained the same way on CPU in about a minute.
2. **Make the labelling convention for mixed reviews learnable.** Train mixed reviews, which are 35% of the errors, with soft labels: label smoothing toward neutral for rows with contrast wording. Or add near-duplicate pairs so the model sees both halves. Test on one XLM-R seed (~35 min). It's speculative: expect about +0–0.005.
3. **Arabic-script reviews**: add a Darija-aware member *only if* it beats XLM-R on the Arabic and Arabizi rows (check its out-of-fold scores per segment before blending). DziriBERT scored 0.729 overall earlier; its per-segment strength is still unmeasured.
4. **Don't spend time on** bias tuning, per-segment thresholds or stacking. All three lost under the nested check.

The ceiling is real. With 2–4% wrong labels in the test set as well, macro-F1 above about 0.84–0.85 out-of-fold is unlikely for any model.
