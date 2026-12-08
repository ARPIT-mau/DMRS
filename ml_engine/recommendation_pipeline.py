"""End-to-end recommendation pipeline: training, persistence and inference."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from ml_engine import settings
from ml_engine.collaborative.item_based import ItemKNN
from ml_engine.collaborative.user_based import UserKNN
from ml_engine.content_based.recommender import ContentBasedRecommender
from ml_engine.data_preprocessing.split import IdIndex
from ml_engine.debiasing.popularity import PopularityModel
from ml_engine.debiasing.reranker import fairness_rerank, rank_candidates
from ml_engine.hybrid.hybrid_model import HybridRecommender, HybridWeights, UserSignals, min_max

ARTIFACT_VERSION = 1


@dataclass
class Recommendation:
    item_index: int
    hybrid_score: float
    fair_score: float
    conventional_rank: int  # 1-based position without fairness re-ranking
    components: dict[str, float] = field(default_factory=dict)


def genre_token(genre: str) -> str:
    return f"genre_{re.sub(r'[^a-z]', '', genre.lower())}"


class RecommendationPipeline:
    def __init__(self, movies: pd.DataFrame, items: IdIndex, hybrid: HybridRecommender,
                 default_weights: HybridWeights, rerank_pool: int, meta: dict):
        self.movies = movies.reset_index(drop=True)
        self.items = items
        self.hybrid = hybrid
        self.default_weights = default_weights
        self.rerank_pool = rerank_pool
        self.meta = meta
        self.version = ARTIFACT_VERSION

    # ------------------------------------------------------------------ training
    @classmethod
    def train(cls, train_matrix: sparse.csr_matrix, movies: pd.DataFrame, items: IdIndex,
              weights: HybridWeights | None = None, meta: dict | None = None) -> "RecommendationPipeline":
        """Fit every model on training interactions only."""
        weights = weights or HybridWeights.from_dict(settings.DEFAULT_WEIGHTS)
        movies = movies.set_index("item_id").loc[items.ids].reset_index()
        content = ContentBasedRecommender(settings.N_NEIGHBOURS).fit(movies)
        user_knn = UserKNN(settings.N_NEIGHBOURS, settings.CO_RATED_SHRINKAGE).fit(train_matrix)
        item_knn = ItemKNN(settings.N_NEIGHBOURS).fit(train_matrix)
        popularity = PopularityModel(settings.POPULAR_FRACTION, settings.MEDIUM_FRACTION).fit(train_matrix)
        hybrid = HybridRecommender(content, user_knn, item_knn, popularity, settings.COLD_START_MIN_RATINGS)
        return cls(movies, items, hybrid, weights, settings.RERANK_POOL_SIZE, meta or {})

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: Path) -> "RecommendationPipeline":
        pipeline = joblib.load(path)
        if getattr(pipeline, "version", None) != ARTIFACT_VERSION:
            raise RuntimeError("Model artifact is out of date; run `python -m ml_engine.train`.")
        return pipeline

    # ----------------------------------------------------------------- accessors
    @property
    def popularity(self) -> PopularityModel:
        return self.hybrid.popularity

    @property
    def n_items(self) -> int:
        return len(self.items)

    def item_index(self, item_id: int) -> int:
        return int(self.items.to_index([item_id])[0])

    def item_id(self, index: int) -> int:
        return int(self.items.ids[index])

    def vector_from_ratings(self, rated: dict[int, float]) -> np.ndarray:
        """Dense rating vector from {item_id: rating}; unknown ids are ignored."""
        vector = np.zeros(self.n_items)
        for item_id, rating in rated.items():
            try:
                vector[self.item_index(item_id)] = rating
            except KeyError:
                continue
        return vector

    # ----------------------------------------------------------------- inference
    def user_signals(self, ratings: np.ndarray, exclude_user: int | None = None,
                     genres: list[str] | None = None) -> UserSignals:
        tokens = [genre_token(g) for g in genres] if genres else None
        return self.hybrid.signals(ratings, exclude_user, tokens)

    def recommend(self, ratings: np.ndarray, k: int, lam: float, weights: HybridWeights | None = None,
                  genres: list[str] | None = None, exclude_user: int | None = None,
                  signals: UserSignals | None = None) -> list[Recommendation]:
        if k < 1:
            raise ValueError("k must be positive")
        weights = weights or self.default_weights
        signals = signals or self.user_signals(ratings, exclude_user, genres)
        candidates = ratings <= 0
        hybrid = self.hybrid.hybrid_scores(signals, candidates, weights)
        original = rank_candidates(hybrid, candidates)
        conventional_rank = np.empty(self.n_items, dtype=np.int64)
        conventional_rank[original] = np.arange(1, len(original) + 1)
        top, fair = fairness_rerank(hybrid, self.popularity.normalized, candidates, lam, k, self.rerank_pool)

        parts = None
        if signals.n_ratings > 0:
            parts = np.vstack([min_max(row, candidates) for row in signals.scores])
        results = []
        for index, fair_score in zip(top, fair):
            components = {}
            if parts is not None:
                components = {name: float(parts[row, index]) for row, name in enumerate(("content", "user", "item"))}
            results.append(Recommendation(int(index), float(hybrid[index]), float(fair_score),
                                          int(conventional_rank[index]), components))
        return results

    def similar_items(self, item_index: int, n: int, method: str) -> list[tuple[int, float]]:
        if method == "content":
            return self.hybrid.content.similar_items(item_index, n)
        if method == "audience":
            if self.popularity.counts[item_index] == 0:
                return []
            return self.hybrid.item_knn.similar_items(item_index, n)
        raise ValueError("method must be 'content' or 'audience'")
