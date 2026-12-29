# NewsLens

NewsLens is a small web app for exploring how a traditional machine learning model classifies news text. It accepts an English headline or article excerpt and returns the pattern label learned from its training data. It does not search for evidence or determine whether a claim is true.

The project was built to test a common failure in fake news datasets: a model can learn publisher style and time period instead of factuality. An early Decision Tree reported 99.5% accuracy on an ISOT random split, but its most important feature was `reuters`. The current site reports an independent article test alongside the source-matched ISOT score so that difference is visible.

## Stack and layout

The frontend is plain HTML, CSS, and JavaScript. FastAPI validates requests and loads a saved scikit-learn pipeline with Joblib. Training uses pandas, NLTK, and scikit-learn; the [notebook](notebooks/fake_news_detection.ipynb) walks through data inspection, cleaning, feature extraction, model comparison, and evaluation.

- `frontend/` — website and four selectable examples
- `backend/` — prediction API and deployed model
- `src/` — data loading, preprocessing, and training experiments
- `notebooks/` — executed workflow
- `results/` — measured evaluations
- `docs/` and `reports/` — data provenance, reliability notes, and report

## Data and model

The main corpus is the [ISOT Fake News Dataset](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/). The loader combines titles and article text, removes short and duplicate entries, and excludes subject and date from model features. It retains **38,812 cleaned articles**. Class `0` means Fake and class `1` means Real. Explicit publisher signatures are removed in training and inference.

The research notebook also examines a filtered, URL-grouped set of native Indian fact-check claims from [BharatGather](https://huggingface.co/datasets/l3cube-pune/BharatGather). Synthetic and LLM-extracted records are excluded. A separate [184-article collection](https://zenodo.org/records/22068587) is held back for final evaluation. Source links, filters, hashes, and reuse notes are in [dataset provenance](docs/dataset_provenance.md). Raw third-party articles are not included in this repository.

The deployed classifier is the earlier **Passive Aggressive** pipeline using NLTK normalization and word TF-IDF. Its complete preprocessing and vectorizer are saved with the classifier in `backend/models/model.joblib`. A later study compared basic and NLTK text normalization, stemming, Bag of Words, word and character TF-IDF, combined features, and nine classical model families with grouped cross-validation and tuning. The selected experimental Linear SVM was kept as a staged artifact because it did worse on the reserved test. See [the reliability audit](docs/robustness_audit.md) and [full metrics](results/robustness_metrics.json).

| Model | 184-article accuracy | Macro F1 |
|---|---:|---:|
| Deployed Passive Aggressive | 73.4% | 0.728 |
| Staged Linear SVM | 67.4% | 0.672 |

The deployed model reached about 99.3% macro F1 on an ISOT holdout. That source-matched score is much higher than its independent result. The experimental uncertainty rule answered 130 of 184 articles at 71.5% accuracy, so it was not released. The current model also labels the sourced AI4Bharat site example Fake. None of these scores makes a prediction a fact check.

## Run locally

Use Python 3.14 from the repository root. Download `Fake.csv` and `True.csv` from the ISOT source into `data/` if you want to rerun training; see [data/README.md](data/README.md).

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m uvicorn backend.main:app --reload
```

In another terminal:

```powershell
python -m http.server 5500 --directory frontend
```

Open `http://localhost:5500`. The frontend uses the local API automatically on localhost. The API docs are at `http://127.0.0.1:8000/docs`.

To rerun the full notebook, install `notebooks/requirements.txt` with `.venv\Scripts\python -m pip install -r notebooks/requirements.txt`, place the ISOT CSVs in `data/` (or set `ISOT_DATA_DIR`), and open the notebook from the repository root. The experiment script can also run with `.venv\Scripts\python -m src.robust_train --isot-dir data --external-dir data`. It downloads hash-pinned external data into a local cache and writes staged results; it does not replace the deployed model.

## API and deployment

`POST /predict` accepts `{"text":"A headline and article excerpt with at least 50 characters and eight words."}`. The response includes `label`, `model`, and a disclaimer. The deployed model is uncalibrated, so `confidence` is `null`. `GET /health`, `GET /metrics`, and `GET /model-info` provide service status and evaluation details.

The [website](https://newslens-fake-news.netlify.app/) is hosted on Netlify; the [API](https://newslens-fake-news-api.onrender.com/) runs on Render. `netlify.toml` publishes `frontend/`, and `render.yaml` documents the Python service.

## Limits

ISOT's Real and Fake classes differ by publisher, subject, and time period. Removing publisher names does not remove every style cue. The Indian fact-check summaries are a different text format from full articles, and the reserved article set also has source imbalance. Short inputs, new events, and small changes to names or dates are difficult for this model. Check important claims against primary sources.
