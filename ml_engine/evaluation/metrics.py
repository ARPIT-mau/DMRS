"""Ranking, rating-prediction, diversity and fairness metrics."""
from __future__ import annotations

import numpy as np


def precision_at_k(recommended: np.ndarray, relevant: set[int], k: int) -> float:
    return len(set(recommended[:k].tolist()) & relevant) / k


def recall_at_k(recommended: np.ndarray, relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(recommended[:k].tolist()) & relevant) / len(relevant)


def f1_at_k(precision: float, recall: float) -> float:
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def ndcg_at_k(recommended: np.ndarray, relevant: set[int], k: int) -> float:
    """Binary-relevance NDCG."""
    gains = np.array([1.0 if item in relevant else 0.0 for item in recommended[:k]])
    discounts = 1.0 / np.log2(np.arange(2, gains.size + 2))
    ideal_hits = min(len(relevant), k)
    ideal = (1.0 / np.log2(np.arange(2, ideal_hits + 2))).sum()
    return float((gains * discounts).sum() / ideal) if ideal > 0 else 0.0


def rmse(errors: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(errors))))


def mae(errors: np.ndarray) -> float:
    return float(np.mean(np.abs(errors)))


def intra_list_diversity(recommended: np.ndarray, similarity: np.ndarray) -> float:
    """1 - mean pairwise cosine similarity (content features) within one list."""
    n = len(recommended)
    if n < 2:
        return 0.0
    block = similarity[np.ix_(recommended, recommended)]
    mean_similarity = (block.sum() - np.trace(block)) / (n * (n - 1))
    return float(1.0 - mean_similarity)


def gini(exposure: np.ndarray) -> float:
    """Gini coefficient of exposure counts over the whole catalogue (0 = equal)."""
    values = np.sort(np.asarray(exposure, dtype=np.float64))
    total = values.sum()
    if total == 0:
        return 0.0
    n = values.size
    ranks = np.arange(1, n + 1)
    return float((2 * (ranks * values).sum() / (n * total)) - (n + 1) / n)
