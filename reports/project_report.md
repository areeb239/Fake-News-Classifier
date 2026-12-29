# NewsLens: Fake News Detection Using Traditional ML and NLP

**IBM PBEL internship report draft**
**Student, institution, mentor, cohort, and date:** to be supplied and verified.

## Abstract

NewsLens compares nine classical classifiers on the full cleaned ISOT collection plus a group-split native Indian fact-check subset. The selected Linear SVM pipeline was chosen using development macro F1 and group-aware cross-validation before the independent article test was opened. On 184 reserved articles, the previous model scored 0.734 accuracy and 0.728 macro F1, while the new model scored 0.674 accuracy and 0.672 macro F1. The calibrated uncertainty rule answered 130 and abstained on 54 articles. This system recognizes text patterns; it does not verify facts.

## Problem and root cause

The original Decision Tree's reported 99.5% same-dataset accuracy failed on genuine Chandrayaan-3 and WHO examples. The training and inference label mapping was correct (0 = Fake, 1 = Real), and the saved vectorizer was reused correctly. The main problem was source and time confounding: the token `reuters` held about 97.1% of that tree's feature importance. A later Passive Aggressive model still scored about 99.3% on an ISOT holdout but only 50% on 14 earlier out-of-source claims. Those earlier inspected claims are development data in this study, not a fresh final test.

## Data, provenance, and cleaning

The original ISOT CSVs contributed 38,812 cleaned articles after missing/short records, exact duplicates, and conservative near duplicates were handled. Titles and bodies were combined. Subject/date and explicit publisher signatures were excluded from predictive features. The Indian subset uses only native English Fact/Claim records from BoomLive, Factly, and NewsMeter in BharatGather. Synthetic, transcript, and LLM-extracted records were excluded; rows were grouped by fact-check URL to avoid the upstream split overlap. Source URLs, hashes, licensing notes and exact filters are in docs/dataset_provenance.md. Raw third-party article text is not republished.

The model fit used 27,384 records, and 4,658 separate ISOT records calibrated its scores. There were 7,763 ISOT internal test articles, 333 Indian development records, and 32 earlier inspected development claims. The independent final Zenodo article set contained 184 rows after overlap checks. The latter was not used to choose a representation, classifier, parameters, or uncertainty threshold.

## Methods

Representations compared basic, prior NLTK, number-preserving lemmatization, and Porter stemming; Bag of Words, word/character TF-IDF, combined word/character features, n-grams, entity candidates, and text/number signals. The selected representation was basic with bow features and n-grams [1, 2]. Nine models were fitted. Stratified, group-aware cross-validation fitted text normalization and feature extraction inside each fold; promising linear models were tuned by RandomizedSearchCV. The selection rule was: Mean of Indian development and prior-claim development macro F1, then group-aware CV macro F1; Zenodo test sealed until selection.

## Model comparison

| Model | Group CV macro F1 | Indian dev macro F1 | Prior claim dev macro F1 | ISOT test macro F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.950 | 0.894 | 0.716 | 0.987 |
| Multinomial Naive Bayes | 0.901 | 0.445 | 0.423 | 0.955 |
| Complement Naive Bayes | 0.901 | 0.452 | 0.423 | 0.955 |
| Linear SVM | 0.926 | 0.897 | 0.716 | 0.977 |
| Passive Aggressive | 0.938 | 0.870 | 0.648 | 0.978 |
| Decision Tree | 0.905 | 0.822 | 0.590 | 0.955 |
| Random Forest | 0.924 | 0.634 | 0.467 | 0.965 |
| SGD Classifier | 0.946 | 0.757 | 0.654 | 0.986 |
| Soft Voting | 0.942 | 0.796 | 0.619 | 0.984 |
| Linear SVM (tuned) | 0.932 | 0.891 | 0.716 | 0.978 |
| Logistic Regression (tuned) | 0.953 | 0.872 | 0.716 | 0.988 |

The table shows training-fold CV, two development evaluations, and the internal ISOT test. Development scores were used for selection; ISOT accuracy alone was not.

## Independent evaluation and calibration

On the reserved articles, the old model scored accuracy 0.734, macro F1 0.728, confusion matrix [[81, 11], [38, 54]]; the selected model scored accuracy 0.674, precision 0.678, recall 0.674, macro F1 0.672, confusion matrix [[69, 23], [37, 55]]. Rows in each matrix are actual Fake and Real; columns are predicted Fake and Real. The selected model's ISOT holdout accuracy was 0.977 and macro F1 0.977. The headline-only external macro F1 was 0.371.
The uncertainty policy was fixed on development data at a calibrated score threshold of 0.650, at least 12 words, and vocabulary coverage of at least 0.794. It answered 130 of 184 reserved articles (0.707 coverage), with 0.715 accuracy among answered articles when defined. This is selective accuracy, not full-set accuracy. A calibrated score is not a truth probability.

## Diagnostics and deployment

A BoomLive held-out-publisher diagnostic used 134 claim records and scored macro F1 0.888. The temporal and development challenge diagnostics are in results/robustness_metrics.json. Important features and training/prediction timings are also recorded there. The complete calibrated SVM is stored as a staged Joblib artifact. It was not promoted because its reserved-test score and selective accuracy were below the existing classifier. FastAPI continues serving the unchanged Passive Aggressive pipeline, while /metrics and the website report its new independent evaluation.

## Limitations

ISOT publisher, topic, style, and 2016–2017 period differences remain. BharatGather corrected facts and false claims have different writing conventions and may retain verdict cues: top Real-class features in the SVM include 'false', 'misleading', and 'the viral'. The reserved final articles also have publisher imbalance by class, so their score does not measure universal factuality. Short headlines, dates, quantities, and recent events are especially difficult. Text alone cannot establish image or video provenance. The uncertainty rule did not improve external accuracy; accepted predictions can still be wrong. The exact user-entered Aditya-L1 and GST texts were unavailable; independently sourced analogues were used only as diagnostics.

## References

1. University of Victoria ISOT Fake News Detection Datasets: https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/
2. BharatGather dataset card: https://huggingface.co/datasets/l3cube-pune/BharatGather
3. Zenodo 22068587: https://zenodo.org/records/22068587
4. Source-specific challenge links and pinned hashes: docs/dataset_provenance.md and data/development_challenges.jsonl
