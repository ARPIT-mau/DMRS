"""Hybrid recommender: normalise content / user-KNN / item-KNN signals and blend."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ml_engine.collaborative.item_based import ItemKNN
from ml_engine.collaborative.user_based import UserKNN
from ml_engine.content_based.recommender import ContentBasedRecommender
from ml_engine.debiasing.popularity import PopularityModel


@dataclass(frozen=True)
class HybridWeights:
    content: float
    user: float
    item: float

    def __post_init__(self):
        values = (self.content, self.user, self.item)
        if any(v < 0 for v in values) or sum(values) <= 0:
            raise ValueError("hybrid weights must be non-negative with a positive sum")

    @classmethod
    def from_dict(cls, data: dict) -> "HybridWeights":
        return cls(float(data["content"]), float(data["user"]), float(data["item"]))

    def as_array(self) -> np.ndarray:
        return np.array([self.content, self.user, self.item], dtype=np.float64)


@dataclass
class UserSignals:
    """Per-user outputs of the three base models (ranking scores and rating predictions)."""
    n_ratings: int
    scores: np.ndarray  # (3, n_items): content, user, item
    preds: np.ndarray   # (3, n_items): NaN where a model cannot predict
    genre_scores: np.ndarray | None = None


def min_max(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Scale to [0, 1] over the masked entries; entries outside the mask become 0."""
    out = np.zeros_like(values, dtype=np.float64)
    selected = values[mask]
    if selected.size == 0:
        return out
    low, high = selected.min(), selected.max()
    if high - low > 1e-12:
        out[mask] = (selected - low) / (high - low)
    return out


class HybridRecommender:
    def __init__(self, content: ContentBasedRecommender, user_knn: UserKNN, item_knn: ItemKNN,
                 popularity: PopularityModel, cold_start_min_ratings: int):
        self.content = content
        self.user_knn = user_knn
        self.item_knn = item_knn
        self.popularity = popularity
        self.cold_start_min_ratings = cold_start_min_ratings

    def signals(self, ratings: np.ndarray, exclude_user: int | None = None,
                genre_tokens: list[str] | None = None) -> UserSignals:
        n_ratings = int(np.count_nonzero(ratings))
        n_items = ratings.shape[0]
        if n_ratings == 0:
            genre_scores = self.content.score_genres(genre_tokens) if genre_tokens else None
            return UserSignals(0, np.zeros((3, n_items)), np.full((3, n_items), np.nan), genre_scores)
        c_score, c_pred = self.content.infer(ratings)
        u_score, u_pred = self.user_knn.infer(ratings, exclude_user)
        i_score, i_pred = self.item_knn.infer(ratings)
        return UserSignals(n_ratings, np.vstack([c_score, u_score, i_score]), np.vstack([c_pred, u_pred, i_pred]))

    def _effective_weights(self, weights: HybridWeights, n_ratings: int) -> np.ndarray:
        """(3, n_items) per-item weights, renormalised to sum to 1.

        * Users with very few ratings: the noisy user-KNN signal is dropped.
        * Movies with no training ratings: only the content signal is available.
        """
        base = weights.as_array().copy()
        if n_ratings < self.cold_start_min_ratings:
            base[1] = 0.0
        per_item = np.repeat(base[:, None], len(self.popularity.counts), axis=1)
        unseen = self.popularity.counts == 0
        per_item[1:, unseen] = 0.0
        totals = per_item.sum(axis=0)
        # If the weights leave nothing (e.g. content weight 0 on an unseen movie),
        # fall back to content so the movie can still be scored.
        per_item[0, totals <= 0] = 1.0
        return per_item / per_item.sum(axis=0)

    def hybrid_scores(self, signals: UserSignals, candidate_mask: np.ndarray,
                      weights: HybridWeights) -> np.ndarray:
        """Normalised hybrid score in [0, 1] for each candidate (0 elsewhere)."""
        popularity = self.popularity.normalized
        if signals.n_ratings == 0:
            if signals.genre_scores is not None:
                genre = min_max(signals.genre_scores, candidate_mask)
                return min_max(0.8 * genre + 0.2 * popularity, candidate_mask)
            return min_max(popularity, candidate_mask)
        parts = np.vstack([min_max(row, candidate_mask) for row in signals.scores])
        combined = (self._effective_weights(weights, signals.n_ratings) * parts).sum(axis=0)
        return min_max(combined, candidate_mask)

    def predict_ratings(self, signals: UserSignals, weights: HybridWeights,
                        user_mean: float | None) -> np.ndarray:
        """Weighted average of the models' rating predictions, clipped to 1-5."""
        fallback = user_mean if user_mean is not None else self.popularity.global_mean
        if signals.n_ratings == 0:
            return np.full(signals.preds.shape[1], fallback)
        w = self._effective_weights(weights, signals.n_ratings)
        available = ~np.isnan(signals.preds)
        w = np.where(available, w, 0.0)
        total = w.sum(axis=0)
        blended = np.where(available, signals.preds, 0.0)
        pred = np.divide((w * blended).sum(axis=0), total, out=np.full(total.shape, fallback), where=total > 0)
        return np.clip(pred, 1.0, 5.0)
