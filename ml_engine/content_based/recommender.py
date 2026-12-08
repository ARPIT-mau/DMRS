"""Content-based filtering: TF-IDF over genres/metadata + cosine similarity."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from ml_engine.collaborative.neighbourhood import item_neighbourhood


class ContentBasedRecommender:
    def __init__(self, n_neighbours: int, title_weight: float = 0.4):
        self.n_neighbours = n_neighbours
        self.title_weight = title_weight

    def fit(self, movies: pd.DataFrame) -> "ContentBasedRecommender":
        """`movies` needs `genre_text` (genre + decade tokens) and `title_text`."""
        self.genre_vectorizer = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, sublinear_tf=True)
        title_vectorizer = TfidfVectorizer(
            stop_words="english", token_pattern=r"[a-z]{3,}", sublinear_tf=True)
        genre_block = self.genre_vectorizer.fit_transform(movies["genre_text"])
        title_block = title_vectorizer.fit_transform(movies["title_text"])
        self.genre_features = normalize(genre_block).tocsr()
        self.features = normalize(sparse.hstack([genre_block, self.title_weight * title_block])).tocsr()
        self.similarity = cosine_similarity(self.features, dense_output=True).astype(np.float32)
        return self

    def score(self, ratings: np.ndarray) -> np.ndarray:
        """Cosine between each movie and a profile built from the user's liked items."""
        rated = np.flatnonzero(ratings > 0)
        if rated.size == 0:
            return np.zeros(self.features.shape[0])
        values = ratings[rated]
        weights = np.clip(values - values.mean() + 1.0, 0.0, None)
        profile = np.asarray(self.features[rated].T @ weights).ravel()
        length = np.linalg.norm(profile)
        if length == 0:
            return np.zeros(self.features.shape[0])
        return np.asarray(self.features @ profile).ravel() / length

    def score_genres(self, genre_tokens: list[str]) -> np.ndarray:
        """Cold-start profile built purely from the user's preferred genres."""
        query = self.genre_vectorizer.transform([" ".join(genre_tokens)])
        if query.nnz == 0:
            return np.zeros(self.features.shape[0])
        query = normalize(query)
        return np.asarray((self.genre_features @ query.T).todense()).ravel()

    def infer(self, ratings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (profile-cosine ranking score, neighbourhood rating prediction)."""
        _, pred = item_neighbourhood(self.similarity, ratings, self.n_neighbours)
        return self.score(ratings), pred

    def similar_items(self, item_index: int, n: int) -> list[tuple[int, float]]:
        row = self.similarity[item_index].copy()
        row[item_index] = -np.inf
        top = np.argsort(-row, kind="stable")[:n]
        return [(int(i), float(row[i])) for i in top if row[i] > 0]
