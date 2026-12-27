# Viva and demonstration guide

## Short introduction

“My project is an English news text classifier. I trained several models on the ISOT dataset using TF-IDF features, chose the final model through cross-validation, and connected it to a FastAPI backend and a JavaScript website. The model detects patterns associated with dataset labels; it does not verify facts.”

## Three-to-five-minute demonstration

1. Open the home page and explain the objective and disclaimer.
2. Paste a genuine, previously unseen article excerpt you are permitted to use. Click **Analyze news** and explain the returned pattern label.
3. Open the performance section and describe held-out macro F1 and the confusion matrix.
4. Show `/docs` on the backend and the `/predict` request schema.
5. Show `src/train.py`, `results/metrics.json` and the dataset acquisition instructions.
6. End with dataset bias, source shortcuts and the difference between classification and fact-checking.

## Likely questions

**What is NLP here?** Turning article text into a consistent numerical representation so a classifier can learn patterns.

**Why TF-IDF?** It weights terms by their frequency in one article and rarity across articles, producing sparse features suited to many linear classifiers.

**Why a pipeline?** Cleanup, feature fitting and classification stay together, so cross-validation and live prediction use the same operations.

**Why macro F1?** It averages F1 across both labels, giving each class equal weight.

**What do FastAPI, Uvicorn and Pydantic do?** FastAPI defines HTTP routes, Uvicorn runs the ASGI server, and Pydantic validates request and response data.

**How does the browser call the model?** JavaScript `fetch` posts JSON to `/predict`; FastAPI validates the text and calls the loaded Joblib pipeline.

**Why can high accuracy mislead?** Same-dataset test samples can share publisher style, topics and period with training samples. A model can exploit those patterns without checking evidence.

**What happens on Netlify and Render?** Netlify serves the static browser files. Render runs the Python API and loads the model artifact. CORS allows the site origin to call the API.

**What would improve the project?** Use verified reusable data from multiple publishers and periods, test new sources, inspect errors, and calibrate any future probability display.
