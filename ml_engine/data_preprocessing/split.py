"""Reproducible per-user train/test split and the sparse user-item matrix."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse


def split_ratings(ratings: pd.DataFrame, test_ratio: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out `test_ratio` of every user's ratings (at least one, never all).

    Ratings are sorted first so the split depends only on the seed.
    """
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio must be in (0, 1)")
    ordered = ratings.sort_values(["user_id", "item_id"]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    is_test = np.zeros(len(ordered), dtype=bool)
    for positions in ordered.groupby("user_id").indices.values():
        if len(positions) < 2:
            continue
        n_test = min(max(1, int(round(len(positions) * test_ratio))), len(positions) - 1)
        is_test[rng.choice(positions, size=n_test, replace=False)] = True
    return ordered[~is_test].reset_index(drop=True), ordered[is_test].reset_index(drop=True)


@dataclass(frozen=True)
class IdIndex:
    """Bidirectional mapping between external ids and contiguous matrix indices."""
    ids: np.ndarray

    @classmethod
    def from_ids(cls, ids) -> "IdIndex":
        return cls(np.unique(np.asarray(ids, dtype=np.int64)))

    def __len__(self) -> int:
        return len(self.ids)

    def to_index(self, values) -> np.ndarray:
        values = np.asarray(values, dtype=np.int64)
        idx = np.searchsorted(self.ids, values)
        valid = (idx < len(self.ids)) & (self.ids[np.minimum(idx, len(self.ids) - 1)] == values)
        if not valid.all():
            raise KeyError(f"unknown ids: {values[~valid][:5].tolist()}")
        return idx


def build_rating_matrix(ratings: pd.DataFrame, users: IdIndex, items: IdIndex) -> sparse.csr_matrix:
    """Sparse users x items matrix; zero means "not rated" (ratings are 1-5)."""
    rows = users.to_index(ratings["user_id"])
    cols = items.to_index(ratings["item_id"])
    return sparse.csr_matrix(
        (ratings["rating"].to_numpy(dtype=np.float64), (rows, cols)),
        shape=(len(users), len(items)),
    )
