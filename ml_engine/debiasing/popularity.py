"""Training-set popularity statistics and popularity groups."""
from __future__ import annotations

import numpy as np
from scipy import sparse

GROUPS = ("popular", "medium", "long_tail")


class PopularityModel:
    def __init__(self, popular_fraction: float, medium_fraction: float):
        self.popular_fraction = popular_fraction
        self.medium_fraction = medium_fraction

    def fit(self, train_matrix: sparse.csr_matrix) -> "PopularityModel":
        """Everything here is computed from training interactions only."""
        n_items = train_matrix.shape[1]
        self.counts = np.asarray(train_matrix.getnnz(axis=0)).ravel().astype(np.int64)
        sums = np.asarray(train_matrix.sum(axis=0)).ravel()
        self.mean_rating = np.divide(sums, self.counts, out=np.zeros(n_items), where=self.counts > 0)
        self.global_mean = float(train_matrix.data.mean())

        log_counts = np.log1p(self.counts)
        top = log_counts.max()
        self.normalized = log_counts / top if top > 0 else np.zeros(n_items)

        order = np.lexsort((np.arange(n_items), -self.counts))  # by count desc, index asc
        n_popular = int(round(self.popular_fraction * n_items))
        n_medium = int(round(self.medium_fraction * n_items))
        group_ids = np.full(n_items, 2, dtype=np.int8)
        group_ids[order[:n_popular]] = 0
        group_ids[order[n_popular:n_popular + n_medium]] = 1
        self.group_ids = group_ids
        return self

    def group_name(self, item_index: int) -> str:
        return GROUPS[int(self.group_ids[item_index])]

    def shrunk_mean(self, strength: float = 5.0) -> np.ndarray:
        """Bayesian-shrunk item mean: the rating baseline for popularity ranking."""
        return (self.mean_rating * self.counts + self.global_mean * strength) / (self.counts + strength)
