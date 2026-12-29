# Viva and demonstration guide

## Short introduction

“My project is an English news text classifier. I compared nine traditional models using the full cleaned ISOT data and a group-split Indian fact-check subset. I chose the final model with development data and grouped cross-validation, then evaluated it on a reserved external article set. FastAPI serves the saved pipeline to a JavaScript website. The model detects patterns associated with dataset labels; it does not verify facts.”

## Three-to-five-minute demonstration

1. Open the home page and explain the objective and disclaimer.
2. Paste a genuine article excerpt you are permitted to use. Click **Analyze news** and explain a Likely or Uncertain output without treating it as a fact check.
3. Open the performance section and distinguish the independent article test from the ISOT internal test. Explain macro F1, coverage, and the confusion matrix.
4. Show `/docs` on the backend and the `/predict` request schema.
5. Show `src/robust_train.py`, `results/robustness_metrics.json`, the executed notebook, and the dataset provenance notes.
6. End with dataset bias, source shortcuts and the difference between classification and fact-checking.

## Likely questions

**What is NLP here?** Turning article text into a consistent numerical representation so a classifier can learn patterns.

**Why TF-IDF?** It weights terms by their frequency in one article and rarity across articles, producing sparse features suited to many linear classifiers.

**Why a pipeline?** Cleanup, feature fitting and classification stay together, so cross-validation and live prediction use the same operations.

**Why group by fact-check URL?** The same corrected fact and false claim can share a source URL. Keeping each URL in one fold prevents related examples from leaking across training and validation.

**What does Uncertain mean?** The calibrated model score, input length, or familiar-word coverage did not pass a threshold chosen on development data. The threshold does not guarantee that accepted labels are correct.

**Why compare full articles and headlines?** A short headline has less context and may overemphasize a date or name; both are measured on the same reserved external set without using it for selection.

**Why macro F1?** It averages F1 across both labels, giving each class equal weight.

**What do FastAPI, Uvicorn and Pydantic do?** FastAPI defines HTTP routes, Uvicorn runs the ASGI server, and Pydantic validates request and response data.

**How does the browser call the model?** JavaScript `fetch` posts JSON to `/predict`; FastAPI validates the text and calls the loaded Joblib pipeline.

**Why can high accuracy mislead?** Same-dataset test samples can share publisher style, topics and period with training samples. A model can exploit those patterns without checking evidence.

**What happens on Netlify and Render?** Netlify serves the static browser files. Render runs the Python API and loads the model artifact. CORS allows the site origin to call the API.

**What would improve the project?** Use verified reusable data from multiple publishers and periods, test new sources, inspect errors, and calibrate any future probability display.
