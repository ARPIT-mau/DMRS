"""Shared paths and experiment constants for the ML engine."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
DATASET_DIRNAME = "ml-100k"
DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

RANDOM_SEED = 42
TEST_RATIO = 0.2
LIKE_THRESHOLD = 4.0  # ratings >= this count as relevant in the test protocol
EVAL_K = 10

N_NEIGHBOURS = 40
CO_RATED_SHRINKAGE = 20  # significance weighting for user-user similarity
COLD_START_MIN_RATINGS = 5  # below this, user-based CF is not trusted

DEFAULT_WEIGHTS = {"content": 0.2, "user": 0.3, "item": 0.5}
FAIRNESS_LAMBDAS = (0.0, 0.1, 0.2, 0.3, 0.5)
RERANK_POOL_SIZE = 100  # re-ranking only reorders the top-N hybrid candidates

# Popularity groups by rank in training popularity (fractions of the catalogue).
POPULAR_FRACTION = 0.20
MEDIUM_FRACTION = 0.30  # remaining 50 % is the long tail
