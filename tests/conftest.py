"""Shared fixtures. Tests use a small synthetic dataset in the MovieLens 100K file format
(real-data results are produced by `python -m ml_engine.train`, never by tests)."""
from __future__ import annotations

import numpy as np
import pytest

from ml_engine.data_preprocessing import loader
from ml_engine.data_preprocessing.split import IdIndex, build_rating_matrix, split_ratings
from ml_engine.recommendation_pipeline import RecommendationPipeline


def write_synthetic_movielens(directory, n_users=150, n_items=120, seed=7):
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    n_genres = len(loader.GENRES)
    item_genres = np.zeros((n_items, n_genres), dtype=int)
    for i in range(n_items):
        item_genres[i, rng.choice(np.arange(1, n_genres), size=rng.integers(1, 3), replace=False)] = 1
    item_genres[0] = 0  # one movie without genre information
    popularity = 1.0 / np.arange(1, n_items + 1) ** 0.8
    popularity /= popularity.sum()
    rng.shuffle(popularity)

    lines = []
    for i in range(n_items):
        title = f"Film {i + 1}, The ({1970 + i % 28})" if i % 5 == 0 else f"Film {i + 1} ({1970 + i % 28})"
        date = "" if i == 3 else f"01-Jan-{1970 + i % 28}"
        flags = "|".join(str(v) for v in item_genres[i])
        lines.append(f"{i + 1}|{title}|{date}||http://example.org/{i + 1}|{flags}")
    (directory / "u.item").write_text("\n".join(lines), encoding="latin-1")

    rows = []
    taste = rng.integers(1, n_genres, size=(n_users, 2))
    for u in range(n_users):
        picks = rng.choice(n_items, size=rng.integers(20, 50), replace=False, p=popularity)
        for i in picks:
            liked = any(item_genres[i, g] for g in taste[u])
            rating = int(np.clip(round(rng.normal(4.2 if liked else 2.8, 0.8)), 1, 5))
            rows.append(f"{u + 1}\t{i + 1}\t{rating}\t{880000000 + int(rng.integers(0, 10**6))}")
    (directory / "u.data").write_text("\n".join(rows), encoding="utf-8")
    return directory


@pytest.fixture(scope="session")
def synthetic_dir(tmp_path_factory):
    return write_synthetic_movielens(tmp_path_factory.mktemp("ml-synth"))


@pytest.fixture(scope="session")
def dataset(synthetic_dir):
    ratings = loader.load_ratings(synthetic_dir)
    movies = loader.load_movies(synthetic_dir)
    train, test = split_ratings(ratings, 0.2, 42)
    users = IdIndex.from_ids(ratings["user_id"])
    items = IdIndex.from_ids(movies["item_id"])
    matrix = build_rating_matrix(train, users, items)
    return {"ratings": ratings, "movies": movies, "train": train, "test": test,
            "users": users, "items": items, "matrix": matrix}


@pytest.fixture(scope="session")
def pipeline(dataset):
    return RecommendationPipeline.train(dataset["matrix"], dataset["movies"], dataset["items"])
