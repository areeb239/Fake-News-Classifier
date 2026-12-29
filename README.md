# NewsLens: Fake News Detection with Traditional ML and NLP

NewsLens is an IBM PBEL internship project with a Jupyter notebook, a FastAPI prediction service, and a responsive website. It recognizes patterns learned from labeled news text; it does **not** verify claims against evidence. The deployed model returns a Real/Fake pattern label. A staged experimental model supports **Likely Real**, **Likely Fake**, and **Uncertain**, but was not released because it performed worse on the independent test.

## What the study covers

The executed [notebook](notebooks/fake_news_detection.ipynb) starts with raw data inspection, missing values and duplicates, label mapping, source leakage, exploratory plots, and text preprocessing. It compares basic normalization, NLTK lemmatization, number-preserving lemmatization, and stemming. Representations include Bag of Words, word and character TF-IDF, unigrams and bigrams, a word/character FeatureUnion, and simple numeric/text signals. Nine classical models are compared: Logistic Regression, Multinomial and Complement Naive Bayes, Linear SVM, Passive Aggressive, Decision Tree, Random Forest, SGD, and soft voting. Promising models receive randomized hyperparameter tuning.

Preprocessing and vectorization are inside each cross-validation pipeline. The experiment uses the full cleaned ISOT corpus, a group-split subset of native Indian fact-check records for training/development, and an independently sourced article collection for final testing. It measures an ISOT internal holdout, publisher and temporal checks, headline-only predictions, and a calibrated uncertainty policy. **The independent test is opened only after model and policy selection.** The measured results for the deployed model are in [results/metrics.json](results/metrics.json), the full study in [results/robustness_metrics.json](results/robustness_metrics.json), and the interpretation in [docs/robustness_audit.md](docs/robustness_audit.md).

The staged **Linear SVM** candidate scored **67.4% accuracy / 0.672 macro F1** on the 184 reserved articles; the existing **Passive Aggressive** model scored **73.4% / 0.728** on those same articles. The candidate's uncertainty gate answered 130 of 184 at 71.5% accuracy. The existing model remains deployed. Neither result establishes reliable fact verification.

## Root cause of the original 99.5% claim

The old Decision Tree learned source identity: `reuters` contributed about 97.1% of its feature importance. ISOT Real and Fake articles came from different publishers and years, so a random split overstated performance on new events. The class mapping was correct throughout: `0 = Fake`, `1 = Real`. The previous production Passive Aggressive model also achieved about 99.3% on an ISOT holdout but 50% on a small out-of-source set. See [the earlier audit](docs/reliability_audit.md) and [the second study](docs/robustness_audit.md). Correcting a particular example is not evidence that a classifier can fact-check arbitrary news.

## Data and reproducibility

- Download `Fake.csv` and `True.csv` from the [University of Victoria ISOT page](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/) and put them in `data/`, or set `ISOT_DATA_DIR`.
- The study uses only native English Fact/Claim entries from the [BharatGather dataset](https://huggingface.co/datasets/l3cube-pune/BharatGather), excluding synthetic, transcript, and LLM-extracted records. Its original train/test split shares URLs; the loader creates its own URL-grouped split.
- The reserved final collection is [Zenodo record 22068587](https://zenodo.org/records/22068587). It contains 184 original English articles in this study's two classes. Publisher/source differences remain a limitation.
- The source URLs, filtering rules, license notes, and pinned file hashes are in [dataset provenance](docs/dataset_provenance.md). Raw article files are downloaded by the training script into a local cache and are excluded from this repository. ISOT's public page does not give clear redistribution terms, so its raw CSVs are also excluded.

Use Python 3.14 from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -r notebooks/requirements.txt
.venv\Scripts\python -m src.robust_train --isot-dir data --external-dir data
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m uvicorn backend.main:app --reload
```

The script saves a staged `backend/models/robustness_model.joblib` and `results/robustness_metrics.json`. The deployed pair is `backend/models/model.joblib` and `results/metrics.json`; it retains the earlier classifier and now reports its independent 184-article evaluation. To run the notebook, open `notebooks/fake_news_detection.ipynb` from the repository root with Jupyter after acquiring the data. The first run may download NLTK language resources.

Serve the static site in another terminal with `python -m http.server 5500 --directory frontend`, then open `http://localhost:5500`. Swagger is at `http://127.0.0.1:8000/docs`. The public [website](https://newslens-fake-news.netlify.app/) calls the [Render API](https://newslens-fake-news-api.onrender.com/).

## API and interface

`POST /predict` accepts JSON such as `{"text":"A news headline followed by an article of at least fifty characters and eight words."}`. The deployed model returns a Real/Fake pattern label and a disclaimer; its confidence field is null because it is uncalibrated. The staged estimator supports likely/uncertain responses when paired with the experimental metrics file. A calibrated score would **not** be the probability that a claim is factually true. The endpoint limits inputs to 20,000 characters. `/health`, `/metrics`, and `/model-info` expose service health and actual study results. The website reads `/metrics` rather than hardcoding performance figures.

## Limitations and submission

ISOT publisher, style, topic, and 2016–2017 time biases remain after explicit source cleanup. A final article set from different outlets can itself confound publisher with label. Indian fact-check claim summaries and full articles have different lengths and writing styles; the experimental model learned terms such as `false` and `misleading` as Real-class cues. The model has no access to current evidence and cannot check a date, number, image, video, or quote. The experimental uncertainty gate did not improve accuracy on the reserved articles. Read [the report](reports/project_report.md), [submission status](docs/submission_status.md), and [viva guide](docs/viva_guide.md) before submission; student, institution, mentor, and cohort details still require verification.

Repository: [areeb239/Fake-News-Classifier](https://github.com/areeb239/Fake-News-Classifier).
