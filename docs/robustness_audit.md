# NewsLens second reliability study

This document accompanies the executed `notebooks/fake_news_detection.ipynb` and machine-readable `results/robustness_metrics.json`. It records the second experiment prompted by genuine Aditya-L1 news being classified Fake and a false GST/income-tax claim being classified Real. The exact user-entered text was not available during the audit, so `data/development_challenges.jsonl` contains independently sourced paraphrases and matched perturbations. They are diagnostics, not training samples.

## Data and leakage control

- The complete cleaned ISOT collection remains 38,812 articles. Its old Passive Aggressive model scored about 99.3% on an ISOT random split but only 50% on 14 earlier source-linked claims. Those 14 and the other 18 inspected claims are now **development** cases.
- BharatGather is used only after filtering to original, native English BoomLive/Factly/NewsMeter Fact/Claim records. Synthetic records, transcripts and LLM-extracted fields are excluded. The original split shares fact-check URLs; we discard it and split by URL. Publisher names and verdict prefixes are not predictive fields. These summaries differ from full news articles and still contain possible verdict language.
- A separate 184-article Zenodo collection is reserved for the final test. The sources and labels are audited in `docs/dataset_provenance.md`. Raw copyrighted publisher text is cached locally, not included in the repository.
- Normalization and feature extraction are fitted inside stratified, event-grouped training folds. The ISOT internal test, Indian development records, earlier source-linked development cases, calibration split and final external test have distinct roles. The prior user examples are never an unseen final test.

## Experiment

The notebook compares basic text normalization, the previous NLTK lemmatization, a number-preserving lemmatizer and Porter stemming. It compares Bag of Words, word TF-IDF, character TF-IDF, word/character FeatureUnion, unigram-to-trigram word features, numeric/text-length signals and capitalization-based entity candidates. It evaluates Logistic Regression, Multinomial Naive Bayes, Complement Naive Bayes, Linear SVM, Passive Aggressive, Decision Tree, Random Forest, SGD and soft voting. Promising linear candidates are tuned with randomized search. Candidate selection uses development macro F1 and group-aware training CV; the Zenodo labels are not read until that selection and the uncertainty threshold are fixed.

The earlier NLTK tokenizer discarded digits, so dates and quantities were unavailable to that representation. The experiment tests alternatives that preserve them. Some manually matched challenge pairs differ by a single date, number or organization; word statistics alone cannot verify those facts.

## Measured results

The executed notebook completed all 12 code cells. It selected **Linear SVM with basic normalization and Bag of Words** using the predeclared development score (0.807) and grouped training CV. On 184 reserved full articles, the current production Passive Aggressive model scored **73.4% accuracy, 0.728 macro F1**, confusion matrix `[[81, 11], [38, 54]]`. The new SVM scored **67.4% accuracy, 0.672 macro F1**, confusion matrix `[[69, 23], [37, 55]]`. Class order is Fake, Real. The old model therefore remains in production; the SVM is a staged research artifact, not an upgrade.

The development-selected uncertainty policy required a calibrated score of at least **0.65**, at least 12 words, and minimum training-vocabulary coverage. On 365 development cases it answered 105 (28.8% coverage) at 90.5% answered accuracy. On the reserved final set it answered 130 of 184 (70.7% coverage) at **71.5% answered accuracy**. This is below the old model's 73.4% full-set accuracy; neither coverage nor calibration rescued external reliability. The SVM's ISOT internal macro F1 was 0.977, compared with the old model's 0.993. Headline-only and publisher/temporal diagnostics, all model timings, reports, and the selected threshold study are in `results/robustness_metrics.json`.

The added Indian records exposed a new shortcut: top features associated with the Real class include **`false`, `misleading`, `the viral`**, and years such as `2021` and `2024`. These words reflect corrected fact-check summaries, not a general property of true news articles. The selected SVM's ISOT-only ablation scored 0.707 macro F1 on the reserved final set, while the merged version scored 0.672. The Indian records improved certain development checks but reduced transfer to the reserved article collection. This is a concrete domain mismatch, not a label swap. The 14 matched Aditya-L1, GST, ICC and Europa diagnostic inputs mostly returned **Uncertain** under the experimental website rule; a fake ICC headline still returned Likely Real. The exact user-entered Aditya-L1 and GST texts were not supplied, so their particular failures cannot be reproduced exactly.

The production website's external figures should use the **184-article evaluation of its actual deployed Passive Aggressive model**, with the experimental SVM clearly identified separately. No score from this final set is used to retune the SVM. A future iteration needs a new untouched final collection and source-balanced, same-task training data before release.

## Limitations

Likely Real, Likely Fake and Uncertain are model outputs, not independently verified factual verdicts. A calibrated score measures the model's empirical discrimination on its calibration distribution; it is not the probability that a new claim is true. Fact-checking individual dates, numbers, images and events needs outside evidence.
