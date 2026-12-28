# NewsLens: Fake News Detection Using Machine Learning and NLP

**IBM PBEL internship project report draft**  
**Student:** To be supplied  
**Institution, mentor, cohort and submission date:** To be supplied and verified

## Abstract

NewsLens is a traditional machine learning and NLP application with a FastAPI backend and responsive website. An earlier Decision Tree achieved 99.5% accuracy on a random ISOT holdout, yet marked genuine Chandrayaan-3 and WHO news as Fake. An audit found that `reuters` accounted for about 97.1% of the tree's feature importance. We retrained after removing publisher cues and near duplicates, using the entire cleaned ISOT dataset. Four text representations and seven classical classifiers were compared. A source-linked external validation set selected the model, and a separate external test set measured transfer to newer Indian and global claims. The revised model corrected the two reported examples, but external test accuracy remained only 50%. NewsLens is a text-pattern classifier, not a fact checker.

## Problem and objectives

The question is whether a classifier trained on labeled news text transfers beyond its source collection. Objectives were to inspect leakage and label mapping, compare classical NLP pipelines, measure out-of-source performance, save the complete pipeline, and display actual results on a working website. No deep learning, transformer or external AI service is used.

## Data and provenance

The University of Victoria ISOT collection supplies `Fake.csv` (23,481 rows) and `True.csv` (21,417 rows), with `title`, `text`, `subject` and `date`. Label 0 means Fake and label 1 means Real. Reuters articles dominate the Real class; other publishers dominate Fake. Raw articles are excluded from the repository because the source pages do not state clear redistribution terms.

The reliability audit uses 32 original, hand-paraphrased, evidence-linked claims across Indian and global topics. Matched Real/Fake pairs stay together in one split: 16 validation examples, 14 final test examples and two historical WHO diagnostic examples. Sources include ISRO, WHO, PIB, AFP Fact Check and Associated Press. Several cases concern video or image provenance, which text alone cannot establish. This small challenge set is not representative of all current news.

## Root cause

The old model and API used the correct label mapping and the same serialized TF-IDF preprocessing at training and inference. The failure was not a label swap. `reuters` appeared in about 99.8% of cleaned Real articles and 1.2% of cleaned Fake articles, and had about 97.1% tree importance. Old external-test macro F1 was 0.333, with every example predicted Fake. The user's exact Chandrayaan-3 sentence and a WHO-sourced pandemic summary were also predicted Fake.

## Methods

The new loader fills missing text, combines title and body, drops short articles, removes 6,001 exact normalized duplicates and 65 conservative near duplicates. Near duplicates use a 64-bit SimHash of the first 160 normalized words, Hamming distance at most 3 and article-length difference at most 20%; paraphrases can remain. The resulting 38,812 articles comprise 17,883 Fake and 20,929 Real. Subject and date are audit fields only; subject categories were source-specific and would leak labels.

Publisher identifiers, Reuters tags and common web boilerplate are removed inside the saved pipeline. Basic normalization was compared with NLTK tokenization, negation-preserving stopword removal and lemmatization. Bag of Words and TF-IDF each used unigram and bigram features. Feature comparison used 4,000 training-only rows. The full cleaned data entered a stratified 80/20 ISOT split with random state 42: 31,049 training and 7,763 internal test articles. All seven baseline models were fitted on the full training split. Three-fold stratified cross-validation used an 8,000-row training-only subsample, with normalization and vocabulary fitting inside every fold. Two promising families received GridSearchCV tuning, followed by full-training refits.

The selection rule was highest external-validation macro F1, then highest ISOT training-fold CV macro F1. The external test set was not opened until the model family and parameters were selected.

## Measured model comparison

| Model | CV macro F1 | External validation macro F1 | ISOT test macro F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.975 | 0.625 | 0.988 |
| Multinomial Naive Bayes | 0.954 | 0.417 | 0.951 |
| Complement Naive Bayes | 0.954 | 0.492 | 0.952 |
| Linear SVM | 0.985 | 0.625 | 0.993 |
| Passive Aggressive | 0.986 | 0.625 | 0.993 |
| Decision Tree | 0.927 | 0.564 | 0.949 |
| Random Forest | 0.963 | 0.333 | 0.942 |

NLTK plus TF-IDF had the strongest external validation result in the feature study. Passive Aggressive (PA-I via scikit-learn's `SGDClassifier`) won the model tie-break. Tuning did not improve external validation F1 over its baseline. Its ISOT test accuracy and macro F1 were each about 0.993, but its separate external test accuracy was **0.500** and macro F1 was **0.476**, confusion matrix `[[5, 2], [5, 2]]` with rows as actual Fake and Real. Headline-only external test accuracy was 0.571 and macro F1 was 0.563. Training accuracy of 1.0 versus ISOT test accuracy near 0.993 hides the much larger external generalization failure.

The revised model returns Real for the exact Chandrayaan-3 sentence supplied by the user and the WHO-sourced diagnostic. These corrections do not establish reliable factual classification. Coefficients still highlight style and topic proxies such as `washington`, `via`, `video` and `getty` after explicit Reuters tokens are removed. Per-model accuracy, precision, recall, F1, matrices, reports, training time and prediction time are in `results/reliability_metrics.json` and the executed notebook.

## System and verification

The website sends article text to FastAPI `/predict`. Pydantic validates input length, and a trusted Joblib pipeline applies the same NLTK preprocessing, TF-IDF vectorization and Passive Aggressive classifier used in training. The label mapping is checked at API startup. `/metrics` supplies actual external-test performance to the site. Direct Python, API and browser prediction paths were compared for the same input. The responsive visual design is unchanged.

## Limitations and conclusion

The independent test is small, cases are paraphrased, and some require evidence outside the text. ISOT labels are confounded with publisher, topic and 2016–2017 period. Explicit publisher removal cannot erase all stylistic clues. External performance remains near chance. A reliable factuality system would need a larger independently labeled and source-balanced corpus, event- and publisher-grouped evaluation, and access to evidence for each new claim. Neither a model label nor an uncalibrated score is a truth probability. NewsLens is an educational pattern-classification project, not a fact-checking service.

## References

1. Ahmed, H., Traore, I., and Saad, S. (2018). “Detecting opinion spams and fake news using text classification.” *Security and Privacy*. https://doi.org/10.1002/spy2.9
2. University of Victoria ISOT Research Lab, “Fake News Detection Datasets.” https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/
3. ISRO, “Chandrayaan-3.” https://www.isro.gov.in/Chandrayaan3.html
4. WHO, “Director-General's opening remarks at the media briefing on COVID-19, 11 March 2020.” https://www.who.int/news-room/speeches/item/who-director-general-s-opening-remarks-at-the-media-briefing-on-covid-19---11-march-2020
5. Evidence URLs for every external claim are recorded in `data/external_claims.jsonl`.
