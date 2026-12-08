"""Popularity-aware re-ranking of a hybrid recommendation list."""
from __future__ import annotations

import numpy as np


def rank_candidates(scores: np.ndarray, candidate_mask: np.ndarray) -> np.ndarray:
    """Candidate indices ordered by score (descending); ties keep catalogue order."""
    candidates = np.flatnonzero(candidate_mask)
    return candidates[np.argsort(-scores[candidates], kind="stable")]


def fairness_rerank(hybrid_norm: np.ndarray, popularity_norm: np.ndarray, candidate_mask: np.ndarray,
                    lam: float, k: int, pool_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Re-rank with  Fair Score = hybrid_norm - lam * popularity_norm.

    Only the top `pool_size` hybrid candidates are reordered, so every promoted
    movie is already a strong match for the user. With lam == 0 the original
    hybrid ranking is returned unchanged.
    Returns (top-k item indices, fair score for each returned item).
    """
    if lam < 0:
        raise ValueError("lambda must be non-negative")
    original = rank_candidates(hybrid_norm, candidate_mask)
    if lam == 0:
        top = original[:k]
        return top, hybrid_norm[top]
    pool = original[:max(pool_size, k)]
    fair = hybrid_norm[pool] - lam * popularity_norm[pool]
    order = np.argsort(-fair, kind="stable")[:k]
    return pool[order], fair[order]
