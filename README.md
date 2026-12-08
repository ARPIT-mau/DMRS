
# FairFlix - Debiased Movie Recommendation System

A Fairness-Aware Hybrid Movie Recommendation System built using Python, Flask, SQLite, and Machine Learning.

## Overview

FairFlix provides personalized movie recommendations using hybrid recommendation techniques while considering fairness in recommendation rankings.

## Technologies Used

- Python
- Flask
- SQLite
- Scikit-learn
- SciPy
- HTML
- CSS
- JavaScript

## Dataset

MovieLens 100K Dataset.

## Recommendation Techniques

- Content-Based Filtering
- User-Based Collaborative Filtering (User-KNN)
- Item-Based Collaborative Filtering (Item-KNN)
- Hybrid Recommendation
- Popularity-Based Recommendation
- Fairness-Aware Recommendation

## Features

- User Registration and Login
- Movie Discovery
- Movie Rating System
- Personalized Recommendations
- Favourite Genre Selection
- Fairness Penalty (Lambda)
- Fairness Evaluation

## Installation

```bash
git clone https://github.com/ARPIT-mau/DMRS.git
cd DMRS

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

Create a `.env` file using `.env.example` and configure your SECRET_KEY.

## Dataset Setup

Download MovieLens 100K from:

https://grouplens.org/datasets/movielens/100k/

Extract the dataset into:

```text
data/raw/ml-100k/
```

Required files:
- u.data
- u.item

## Train the Model

```bash
python -m ml_engine.train
```

## Run the Application

```bash
python -m backend.app
```

Open in your browser:

http://127.0.0.1:5000

## Run Tests

```bash
python -m pytest tests -q
```

## Project Structure

```text
backend/
frontend/
ml_engine/
data/
models/
tests/
requirements.txt
README.md
```

## Author

ARPIT-mau

## License

For educational and academic purposes.
