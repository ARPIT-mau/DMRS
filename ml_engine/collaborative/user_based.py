"""User-based KNN collaborative filtering (cosine on mean-centred ratings)."""
from __future__ import annotations

import numpy as np
from scipy import sparse

from ml_engine.collaborative.item_based import center_by_user


class UserKNN:
    def __init__(self, n_neighbours: int, shrinkage: float):
        self.n_neighbours = n_neighbours
        self.shrinkage = shrinkage

    def fit(self, matrix: sparse.csr_matrix) -> "UserKNN":
        centered, _ = center_by_user(matrix)
        self.centered = centered.tocsr()
        norms = np.sqrt(np.asarray(self.centered.multiply(self.centered).sum(axis=1)).ravel())
        self.norms = norms
        mask = matrix.copy()
        mask.data = np.ones_like(mask.data)
        self.mask = mask.tocsr()
        # Transposed (item-major) copies make "sum over neighbours" a fast mat-vec.
        self.ratings_t = matrix.T.tocsr()
        self.centered_t = self.centered.T.tocsr()
        self.mask_t = self.mask.T.tocsr()
        return self

    def user_similarities(self, ratings: np.ndarray, exclude_user: int | None = None) -> np.ndarray:
        rated = ratings > 0
        centered = np.where(rated, ratings - ratings[rated].mean(), 0.0) if rated.any() else np.zeros_like(ratings)
        length = np.linalg.norm(centered)
        sims = np.zeros(self.centered.shape[0])
        if length == 0:
            return sims
        denom = self.norms * length
        np.divide(self.centered @ centered, denom, out=sims, where=denom > 0)
        co_rated = self.mask @ rated.astype(np.float64)
        sims *= np.minimum(co_rated, self.shrinkage) / self.shrinkage
        if exclude_user is not None:
            sims[exclude_user] = 0.0
        sims[sims < 0] = 0.0
        if np.count_nonzero(sims) > self.n_neighbours:
            cutoff = np.partition(sims, -self.n_neighbours)[-self.n_neighbours]
            sims[sims < cutoff] = 0.0
        return sims

    def infer(self, ratings: np.ndarray, exclude_user: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return (ranking score, rating prediction) for every item."""
        n_items = self.ratings_t.shape[0]
        rated = ratings > 0
        if not rated.any():
            return np.zeros(n_items), np.full(n_items, np.nan)
        sims = self.user_similarities(ratings, exclude_user)
        raw = self.ratings_t @ sims
        weight = self.mask_t @ sims
        deviation = self.centered_t @ sims
        pred = np.full(n_items, np.nan)
        np.divide(deviation, weight, out=pred, where=weight > 1e-9)
        pred = np.where(weight > 1e-9, ratings[rated].mean() + pred, np.nan)
        return raw, pred
