"""Neighbourhood scoring shared by item-item models (content and collaborative)."""
from __future__ import annotations

import numpy as np


def item_neighbourhood(sim: np.ndarray, ratings: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Score every item from the user's rated items.

    For each target item the `k` most similar *rated* items (positive similarity
    only) are used. Returns:
      raw   - sum(sim * rating): support-aware score used for ranking
      pred  - user_mean + sum(sim * (rating - mean)) / sum(sim): rating prediction,
              NaN where no similar rated item exists
    """
    n_items = sim.shape[0]
    rated = np.flatnonzero(ratings > 0)
    if rated.size == 0:
        return np.zeros(n_items), np.full(n_items, np.nan)

    values = ratings[rated]
    mean = values.mean()
    neighbours = np.clip(sim[:, rated], 0.0, None)
    if rated.size > k:
        cutoff = np.partition(neighbours, rated.size - k, axis=1)[:, rated.size - k][:, None]
        neighbours = np.where(neighbours >= cutoff, neighbours, 0.0)

    raw = neighbours @ values
    weight = neighbours.sum(axis=1)
    deviation = neighbours @ (values - mean)
    pred = np.full(n_items, np.nan)
    np.divide(deviation, weight, out=pred, where=weight > 1e-9)
    pred = np.where(weight > 1e-9, mean + pred, np.nan)
    return raw, pred
