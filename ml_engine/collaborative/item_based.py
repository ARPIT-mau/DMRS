"""Item-based KNN collaborative filtering (adjusted cosine similarity)."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

from ml_engine.collaborative.neighbourhood import item_neighbourhood


def center_by_user(matrix: sparse.csr_matrix) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Subtract each user's mean from their explicit ratings."""
    counts = np.diff(matrix.indptr)
    sums = np.asarray(matrix.sum(axis=1)).ravel()
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    centered = matrix.copy()
    centered.data = centered.data - np.repeat(means, counts)
    return centered, means


class ItemKNN:
    def __init__(self, n_neighbours: int):
        self.n_neighbours = n_neighbours
        self.similarity: np.ndarray | None = None

    def fit(self, matrix: sparse.csr_matrix) -> "ItemKNN":
        centered, _ = center_by_user(matrix)
        self.similarity = cosine_similarity(centered.T.tocsr(), dense_output=True).astype(np.float32)
        return self

    def infer(self, ratings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return item_neighbourhood(self.similarity, ratings, self.n_neighbours)

    def similar_items(self, item_index: int, n: int) -> list[tuple[int, float]]:
        row = self.similarity[item_index].copy()
        row[item_index] = -np.inf
        top = np.argsort(-row, kind="stable")[:n]
        return [(int(i), float(row[i])) for i in top if row[i] > 0]
