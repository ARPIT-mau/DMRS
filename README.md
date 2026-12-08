# FairFlix: Fairness-Aware Hybrid Movie Recommendation System

Flask + SQLite backend, a Scikit-learn/SciPy recommendation engine, and a vanilla HTML/CSS/JS frontend. Trained on MovieLens 100K.

## Requirements

- Windows 11 (any OS with Python works)
- Python 3.10 or newer

## Setup

```powershell
cd Fair-Movie-Recommendation-System
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` and set `SECRET_KEY` to a long random string.

Optional: set `TMDB_API_KEY` (a free v3 key from themoviedb.org) to show real posters. Without it the app shows typographic title cards.

## Dataset

Download MovieLens 100K from https://grouplens.org/datasets/movielens/100k/ and extract it so these files exist:

```
data/raw/ml-100k/u.data
data/raw/ml-100k/u.item
```

If you skip this step, the training script tries to download it automatically. That fails if your network does not trust the GroupLens certificate, so extract it manually in that case.

## Train and evaluate

```powershell
python -m ml_engine.train
```

This does the following:

1. Cleans the data and makes a seeded 80/20 per-user train/test split (`data/processed/`).
2. Fits the content, user-KNN, item-KNN, hybrid and popularity models on the training split only.
3. Saves `models/pipeline.joblib`.
4. Evaluates all models on the same test protocol and writes `models/evaluation.json`.

Options: `--k 10` (list length), `--skip-eval` (train only).

## Run the app

```powershell
python -m backend.app
```

Open http://127.0.0.1:5000. The backend loads the saved model once at startup and refuses to start if `models/pipeline.joblib` is missing.

Host, port, database path and hybrid weights are set in `.env`. Weights changes need no retraining, but the evaluation results reflect the weights used when you ran `train`.

## Using it

1. Register and sign in.
2. Rate films in **Discover** (open a film, use the 1 to 5 control). Optionally choose favourite genres on the **Dashboard**.
3. **For you** shows personalised recommendations. Choose the fairness penalty λ (0, 0.1, 0.2, 0.3, 0.5). λ = 0 is the conventional ranking.
4. **Fairness** shows the evaluation results, plus your own conventional vs fairness-aware lists side by side.

## Tests

```powershell
python -m pytest tests -q
```

Tests use a small synthetic dataset and do not need the real data or a trained model.

## Layout

```
frontend/     index.html, pages/, css/, js/, assets/
backend/      app.py, config.py, routes/, controllers/, services/, database/, utils/
ml_engine/    data_preprocessing/, content_based/, collaborative/, hybrid/,
              debiasing/, evaluation/, recommendation_pipeline.py, train.py
data/         raw/, processed/ (generated)
models/       pipeline.joblib, evaluation.json (generated)
tests/
```

## Troubleshooting

- **"Model artifact not found"**: run `python -m ml_engine.train` first.
- **"Model artifact is out of date"**: retrain after pulling code changes.
- **Sessions reset on every restart**: set a fixed `SECRET_KEY` in `.env`.
- **Fairness page says no results**: `models/evaluation.json` is missing, so run training without `--skip-eval`.
