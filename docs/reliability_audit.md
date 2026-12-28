# NewsLens prediction reliability audit

## Root cause

The original Decision Tree reported 99.5% accuracy on 1,200 random held-out articles from a balanced 6,000-row ISOT sample. Its strongest feature, **`reuters`**, carried about **97.1% of its tree importance**. In the full original collection, Reuters appears in about **99.8% of Real** articles and **1.2% of Fake** articles. The source column names and publication dates were not model features, and the old training and prediction paths used the same serialized TF-IDF pipeline. The problem was therefore **publisher-label confounding**: recognizing the writing or attribution of an ISOT source worked on an in-dataset random split but failed on genuine articles from other topics and sources.

Label mapping was checked end to end: `Fake.csv` → `0` → `Fake`, and `True.csv` → `1` → `Real`. The old model returned `0` for the user's exact Chandrayaan-3 sentence and for a WHO-sourced pandemic summary. This was not a reversed-label bug.

## Data and leakage controls

- Original rows: 44,898 (`Fake.csv`: 23,481; `True.csv`: 21,417).
- The revised loader checks the actual CSV schema, fills missing text, combines title and body, removes very short records, removes **6,001 exact normalized duplicates**, then removes **65 conservative SimHash near duplicates**. It retains **38,812** articles (`0`: 17,883; `1`: 20,929).
- The SimHash check uses the first 160 normalized words, 64-bit fingerprints, Hamming distance at most 3 and article-length difference at most 20%. It can miss paraphrases; no cross-label group was found by this rule.
- Publisher tags and common page boilerplate are removed by the pipeline's preprocessor for both fitting and prediction. Title and body remain as text; `subject` and `date` are excluded. Subject categories were perfectly separated by class in ISOT and would be an obvious shortcut.
- The 80/20 ISOT split is stratified with random state 42. All vectorizers fit inside each cross-validation fold. The 4,000-row representation study and 8,000-row three-fold CV subset come only from the training split; **all seven baseline models fit on the full 31,049-row training split**. The final ISOT test has 7,763 rows.

## External evaluation protocol

[`data/external_claims.jsonl`](../data/external_claims.jsonl) holds 32 hand-paraphrased, evidence-linked claims from [ISRO](https://www.isro.gov.in/Chandrayaan3.html), [WHO](https://www.who.int/news-room/speeches/item/who-director-general-s-opening-remarks-at-the-media-briefing-on-covid-19---11-march-2020), [PIB](https://www.pib.gov.in/Pressreleaseshare.aspx?PRID=2163332&lang=2&reg=48), [AFP Fact Check](https://factcheck.afp.com/doc.afp.com.34QU4GU) and [Associated Press](https://apnews.com/article/7518534f7ae8deccec6836f6b5d0a9af). Each Real/Fake pair covers one topic with similar vocabulary. The split is by topic: 16 validation, 14 final test, and two historical WHO diagnostic cases. The test and diagnostic cases were not used to choose features, model family or hyperparameters. These are short *claims*, not entire third-party articles, and several concern images/videos whose provenance cannot be verified from text alone.

The original model predicted every external validation and test example as Fake: external test **50.0% accuracy**, **0.333 macro F1**, confusion matrix `[[7, 0], [7, 0]]` (rows are actual Fake, Real). The user's exact Chandrayaan sentence also returned Fake.

## Revised experiment and measured outcome

Basic normalization and NLTK tokenization, stopword removal and lemmatization were compared with Bag of Words and TF-IDF, each using unigrams and bigrams. NLTK + TF-IDF had the highest external validation macro F1 in the representation study. Logistic Regression, Multinomial Naive Bayes, Complement Naive Bayes, Linear SVM, Passive Aggressive (scikit-learn PA-I via `SGDClassifier`), Decision Tree and Random Forest were compared. The leading two families were tuned with GridSearchCV on training-only folds.

| Baseline model | ISOT training-fold CV macro F1 | External validation macro F1 | ISOT held-out macro F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.975 | 0.625 | 0.988 |
| Multinomial Naive Bayes | 0.954 | 0.417 | 0.951 |
| Complement Naive Bayes | 0.954 | 0.492 | 0.952 |
| Linear SVM | 0.985 | 0.625 | 0.993 |
| Passive Aggressive | 0.986 | 0.625 | 0.993 |
| Decision Tree | 0.927 | 0.564 | 0.949 |
| Random Forest | 0.963 | 0.333 | 0.942 |

Passive Aggressive was selected by **external validation macro F1 (0.625)**, then ISOT cross-validation macro F1 (0.986) as the tie-breaker. Its ISOT test accuracy was **0.9929** and macro F1 **0.9929**. Its **reserved external test** accuracy was **0.500** and macro F1 **0.476**, confusion matrix `[[5, 2], [5, 2]]`. Headline-only external test accuracy was **0.571** and macro F1 **0.5625**. The revised model returns Real for the user's exact Chandrayaan sentence and the WHO-sourced pandemic summary, while the old model returned Fake for both.

**This is a limited improvement, not a reliable fact checker.** The full external test score remains near chance. After removing explicit Reuters tokens, top model features still include source and style proxies such as `washington`, `via`, `video` and `getty`. Training accuracy is 1.0 while ISOT test accuracy is about 0.993; the much larger external gap shows dataset shift that a random ISOT test split misses. A substantially larger, independently labeled, source-balanced and event-grouped dataset is needed before claims about real-world reliability. Neither a model label nor its margin establishes factual correctness.

Machine-readable per-model accuracy, precision, recall, F1, confusion matrices, classification reports, cross-validation, training time, prediction time, feature study and per-claim outputs are in [`results/reliability_metrics.json`](../results/reliability_metrics.json). The executed [`notebooks/fake_news_detection.ipynb`](../notebooks/fake_news_detection.ipynb) reproduces the experiment. The website displays the **external test** numbers as its primary performance figures, with the small sample size stated beside them.
