# Fake News Detection Using Machine Learning and NLP

**IBM PBEL internship project report draft**  
**Student:** To be supplied  
**Institution, mentor, cohort and submission date:** To be supplied and verified

## Abstract

This project demonstrates a web application that classifies English news text using TF-IDF features and a machine learning model. A reproducible training script compares six algorithms using cross-validation, selects a model, and evaluates it on a held-out test set. A FastAPI service loads the saved pipeline and exposes a prediction endpoint, while a responsive HTML, CSS and JavaScript frontend calls that endpoint. The prediction is a dataset similarity estimate, not an independent check of facts.

## Problem statement and objectives

Online news is difficult to assess at scale. The objective here is to study whether lexical patterns can distinguish the ISOT dataset's fake and real labels, then present the classifier through a working site. Supporting objectives are to measure generalization within that dataset, document limitations, and provide reproducible training and deployment steps.

## Literature review

Ahmed, Traore and Saad studied text classification for fake news and opinion spam. Their work and the related ISOT dataset motivate an n-gram based baseline. TF-IDF represents term importance, while linear classifiers provide efficient baselines for sparse text. This project compares them with Naive Bayes, a decision tree, a random forest and a passive aggressive classifier.

## Dataset

The University of Victoria ISOT dataset consists of `Fake.csv` and `True.csv` with title, text, subject and date columns. The creators describe mainly 2016–2017 political and world news, with real articles from Reuters and fake articles from multiple other sources. This source relationship may make writing style and publisher identity predictive even when claims are not checked. The original article text stays out of the repository because redistribution terms were not clearly stated. See `data/README.md`.

## Methodology

The training script joins title and text, removes empty and exact duplicate normalized articles, then uses a stratified 80/20 train-test split with seed 42. TF-IDF with unigram and bigram features is fitted within a scikit-learn pipeline, which prevents vocabulary information from the test set entering training. Lowercasing, HTML cleanup, URL normalization and punctuation cleanup are applied consistently. Negation words are retained.

Six models are compared using three-fold stratified cross-validation on the training set. The model with the highest mean cross-validation macro F1 is selected. Its held-out metrics and confusion matrix are written to `results/metrics.json`. The website reads this file through the API.

The original files contained 23,481 fake and 21,417 real rows. Cleaning removed 6,069 exact normalized duplicates; then 3,000 rows per class were sampled. The resulting train and test sets had 4,800 and 1,200 articles, respectively. The Decision Tree had the highest training-fold mean macro F1 (0.9912) and was selected. Its held-out accuracy, macro precision, macro recall and macro F1 were each 0.9950. Its training macro F1 was 1.0, indicating a perfect fit on the training sample. A high same-dataset score remains vulnerable to the source and time-period biases described below.

The held-out ROC-AUC was 0.9950. The application does not show prediction confidence because its probability values were not calibrated.

No missing values were observed in the original four dataset columns. The selected model's confusion matrix had 597 correct fake predictions, 597 correct real predictions and three mistakes in each direction. Frequent words included “trump,” “said,” and “president,” reflecting the political focus of the source material. Figures generated from the sampled dataset are in `results/figures/`.

## System architecture

```text
Browser (HTML/CSS/JavaScript)
       │ Fetch API: POST /predict
       ▼
FastAPI + Pydantic validation
       │
       ▼
Joblib scikit-learn Pipeline
       │ normalize → TF-IDF → classifier
       ▼
Fake/Real pattern label
```

## Testing and evaluation

The test suite checks text cleanup, saved artifact loading, API metadata, validation errors and a real model-backed prediction. The training script saves EDA and evaluation plots under `results/figures/`. Record the actual test command and outcome after execution; do not substitute claimed results.

## Deployment

The repository is published at https://github.com/areeb239/Fake-News-Classifier. The frontend is configured for Netlify and the API for Render. Deployment requires a configured backend URL in `frontend/js/config.js` and an `ALLOWED_ORIGINS` value matching the public Netlify origin. The services have not been published from this draft.

## Limitations and future work

This classifier may learn publisher, topic and time-period shortcuts. Exact duplicate removal does not eliminate paraphrases or syndicated near-duplicates. Random train-test splits do not measure performance on unseen publishers or current events. Future work should test publisher-held-out and time-based splits, use an independently sourced dataset with clear reuse rights, and evaluate calibrated probabilities before displaying confidence.

## Conclusion

The project offers an end-to-end example of a machine learning model served through a real website. Its scores describe a particular dataset and experimental split. They should not be treated as truth scores for individual news claims.

## References

1. H. Ahmed, I. Traore, and S. Saad, “Detecting opinion spams and fake news using text classification,” *Security and Privacy*, 2018. https://doi.org/10.1002/spy2.9
2. University of Victoria ISOT Research Lab, “Fake News Detection Datasets.” https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/
3. scikit-learn, “TfidfVectorizer.” https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html

