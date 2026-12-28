# NewsLens — Fake News Detection Using Machine Learning and NLP

A third-year B.Tech IBM PBEL internship project: a real FastAPI prediction service connected to a responsive HTML, CSS and JavaScript website. **This is a text-pattern classifier, not a fact-checking service.** Its labels mean that text resembles examples labeled fake or real in its training dataset.

## What is included

- Seven reproducible classical ML comparisons, with NLTK/basic normalization and Bag of Words/TF-IDF feature experiments
- Full cleaned ISOT training, a source-linked external validation/test audit and a saved Joblib pipeline
- FastAPI routes `/`, `/health`, `/predict`, `/metrics`, `/model-info` and `/docs`
- A responsive frontend with validation, loading and error states, and live evaluation figures
- Tests, a Jupyter notebook, report draft and viva guide

## Architecture

```text
User → HTML/CSS/JavaScript → Fetch API → FastAPI/Pydantic
                                      ↓
                      Joblib pipeline: normalize → TF-IDF → classifier
                                      ↓
                              Pattern label + disclaimer
```

## Dataset and evaluation

The source is the [University of Victoria ISOT Fake News Dataset](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/). Its [description](https://onlineacademiccommunity.uvic.ca/isot/wp-content/uploads/sites/7295/2023/02/ISOT_Fake_News_Dataset_ReadMe.pdf) identifies `Fake.csv` and `True.csv`, their columns, and the 2016–2017 source collection. The research lab does not publish clear article redistribution terms on these pages, so original CSV files are excluded. Follow [data/README.md](data/README.md) to acquire them directly. No license is asserted for the dataset.

The previous 99.5% Decision Tree result was misleading for new topics: `reuters` carried about 97.1% of that tree's feature importance. The new experiment uses **all 38,812 cleaned ISOT articles** after exact and conservative near-duplicate removal. It compares seven classical classifiers and selects with a separate 16-claim external validation set. A different 14-claim external test set is opened only after selection. Preprocessing and unigram/bigram feature extraction are inside each training pipeline and cross-validation fold.

The selected **Passive Aggressive** pipeline uses NLTK preprocessing and TF-IDF. It reached **0.993 ISOT held-out macro F1**, but only **0.476 macro F1 and 50% accuracy** on the small external test. The previous model's external macro F1 was **0.333**. The website shows the external test result as its primary score. Full per-model comparisons, timings, reports and the evidence-linked cases are in [the reliability audit](docs/reliability_audit.md) and [machine-readable metrics](results/reliability_metrics.json). These results do not establish factual correctness.

## Run locally

Use Python 3.14 and run commands from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m src.reliability_train --data-dir data
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m uvicorn backend.main:app --reload
```

In another terminal, serve the frontend:

```powershell
python -m http.server 5500 --directory frontend
```

Open `http://localhost:5500`. Swagger documentation is at `http://127.0.0.1:8000/docs`. Obtain the CSVs first as described above. The training script writes a staged model to `backend/models/reliability_model.joblib` and detailed results to `results/reliability_metrics.json`; promote both model and metrics together only after reviewing the external test and API tests.

## Run the full Jupyter notebook

The executed [fake_news_detection.ipynb](notebooks/fake_news_detection.ipynb) walks through the raw data and old model audit, source cleanup, duplicate checks, external claims, feature experiments, seven classifiers, cross-validation, tuning, held-out evaluation and saved pipeline. Install its optional dependencies and open it from the repository root:

```powershell
.venv\Scripts\python -m pip install -r notebooks/requirements.txt
.venv\Scripts\python -m jupyter notebook notebooks/fake_news_detection.ipynb
```

Place `Fake.csv` and `True.csv` in `data/` first, or set `ISOT_DATA_DIR` to their folder. The notebook downloads NLTK language resources on first run. Label `0` means Fake and `1` means Real. The old notebook artifact remains under `notebooks/artifacts/` for historical comparison; the current production artifact is `backend/models/model.joblib`.

## API

`POST /predict` accepts JSON like `{"text":"A news headline and article of at least 50 characters and eight words..."}`. It returns `label`, `confidence` (currently `null` because the score is not calibrated), `model` and `disclaimer`. Inputs are limited to 20,000 characters. `/metrics` returns the genuine evaluation JSON. `/model-info` describes the model and data. `/health` reports model availability.

## Deployment preparation

The [public website](https://newslens-fake-news.netlify.app) is deployed on Netlify and calls the [Render API](https://newslens-fake-news-api.onrender.com). The API's `/health`, `/docs` and `/predict` routes, the Netlify page, browser prediction and CORS origin were checked. The current Netlify deployment was uploaded from the tested `frontend/` files; subsequent frontend changes need another Netlify deployment.

## Project files

`src/reliability_train.py` is the current experiment and `src/reliability_preprocessing.py` is the shared serving normalizer; `src/train.py` and `src/preprocessing.py` document the previous baseline. `notebooks/fake_news_detection.ipynb` is the executable walkthrough. `backend/` contains the API and trusted model artifact. `frontend/` is the static site. `results/` contains actual evaluations. `reports/` contains an earlier [PDF report draft](reports/project_report.pdf) and its editable Markdown source; update that draft with the reliability results before internship submission.

## Limitations

The ISOT Real class comes primarily from Reuters while Fake articles come from other outlets. Removing explicit source tokens leaves style and topic proxies: the new model still scores near chance on the small independent test. The external cases are hand-paraphrased and several require checking video or image provenance, which text cannot do. The app does not retrieve evidence or verify claims. Predictions should never be used as authoritative factual judgments.

## References

- H. Ahmed, I. Traore and S. Saad, “[Detecting opinion spams and fake news using text classification](https://doi.org/10.1002/spy2.9),” *Security and Privacy*, 2018.
- [scikit-learn TF-IDF documentation](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html).

## Repository and submission details

GitHub repository: [areeb239/Fake-News-Classifier](https://github.com/areeb239/Fake-News-Classifier). Author, institution, mentor and cohort deadline must be supplied and verified before final submission. See [docs/submission_status.md](docs/submission_status.md).
