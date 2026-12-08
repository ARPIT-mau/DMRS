"""Evaluate every model under one protocol (same users, candidates, K and test set)."""
from __future__ import annotations

from collections import defaultdict
from typing import Callable

import numpy as np
import pandas as pd
from scipy import sparse

from ml_engine import settings
from ml_engine.data_preprocessing.split import IdIndex
from ml_engine.debiasing.popularity import GROUPS
from ml_engine.debiasing.reranker import fairness_rerank, rank_candidates
from ml_engine.evaluation import metrics
from ml_engine.recommendation_pipeline import RecommendationPipeline

MODEL_LABELS = {
    "popularity": "Popularity baseline",
    "content": "Content-based",
    "user_knn": "User-based KNN",
    "item_knn": "Item-based KNN",
    "hybrid": "Hybrid",
}


def _lambda_key(lam: float) -> str:
    return f"fair_hybrid_{lam:g}"


def evaluate(pipeline: RecommendationPipeline, train_matrix: sparse.csr_matrix, test: pd.DataFrame,
             users: IdIndex, k: int = settings.EVAL_K, lambdas=settings.FAIRNESS_LAMBDAS,
             like_threshold: float = settings.LIKE_THRESHOLD,
             progress: Callable[[int, int], None] | None = None) -> dict:
    """Return a JSON-serialisable evaluation report.

    Ranking: for every user with >= 1 relevant (rating >= threshold) test item, rank all
    items the user has not rated in training and score the top-K against the test set.
    Rating metrics: every test rating, predicted from training data only.
    """
    n_items = pipeline.n_items
    popularity = pipeline.popularity
    similarity = pipeline.hybrid.content.similarity
    weights = pipeline.default_weights
    lambdas = sorted({float(x) for x in lambdas} | {0.0})

    test_users = users.to_index(test["user_id"])
    test_items = pipeline.items.to_index(test["item_id"])
    test_ratings = test["rating"].to_numpy()
    by_user = defaultdict(list)
    for position, user_index in enumerate(test_users):
        by_user[int(user_index)].append(position)

    model_keys = ["popularity", "content", "user_knn", "item_knn", "hybrid"] + [
        _lambda_key(lam) for lam in lambdas if lam > 0]
    ranking = {key: defaultdict(list) for key in model_keys}
    exposure = {key: np.zeros(n_items) for key in model_keys}
    rec_lists = {key: [] for key in model_keys}
    errors = {key: np.full(len(test), np.nan) for key in ("popularity", "content", "user_knn", "item_knn", "hybrid")}

    baseline_pred = popularity.shrunk_mean()
    popularity_order_scores = popularity.counts.astype(np.float64)
    users_evaluated = 0

    for step, (user_index, positions) in enumerate(by_user.items()):
        vector = train_matrix.getrow(user_index).toarray().ravel()
        signals = pipeline.user_signals(vector, exclude_user=user_index)
        user_mean = vector[vector > 0].mean() if (vector > 0).any() else None
        candidates = vector <= 0
        positions = np.asarray(positions)
        items_here = test_items[positions]
        truth = test_ratings[positions]

        # ---- rating prediction (all test ratings of this user)
        fallback = user_mean if user_mean is not None else popularity.global_mean
        raw_preds = {
            "popularity": baseline_pred,
            "content": signals.preds[0],
            "user_knn": signals.preds[1],
            "item_knn": signals.preds[2],
        }
        for key, pred in raw_preds.items():
            filled = np.clip(np.where(np.isnan(pred), fallback, pred), 1.0, 5.0)
            errors[key][positions] = filled[items_here] - truth
        hybrid_pred = pipeline.hybrid.predict_ratings(signals, weights, user_mean)
        errors["hybrid"][positions] = hybrid_pred[items_here] - truth

        # ---- ranking
        relevant = {int(i) for i, r in zip(items_here, truth) if r >= like_threshold}
        if not relevant:
            continue
        users_evaluated += 1
        hybrid_norm = pipeline.hybrid.hybrid_scores(signals, candidates, weights)
        lists = {
            "popularity": rank_candidates(popularity_order_scores, candidates)[:k],
            "content": rank_candidates(signals.scores[0], candidates)[:k],
            "user_knn": rank_candidates(signals.scores[1], candidates)[:k],
            "item_knn": rank_candidates(signals.scores[2], candidates)[:k],
        }
        for lam in lambdas:
            key = "hybrid" if lam == 0 else _lambda_key(lam)
            lists[key], _ = fairness_rerank(hybrid_norm, popularity.normalized, candidates,
                                            lam, k, pipeline.rerank_pool)
        for key, top in lists.items():
            precision = metrics.precision_at_k(top, relevant, k)
            recall = metrics.recall_at_k(top, relevant, k)
            ranking[key]["precision"].append(precision)
            ranking[key]["recall"].append(recall)
            ranking[key]["f1"].append(metrics.f1_at_k(precision, recall))
            ranking[key]["ndcg"].append(metrics.ndcg_at_k(top, relevant, k))
            ranking[key]["diversity"].append(metrics.intra_list_diversity(top, similarity))
            exposure[key][top] += 1
            rec_lists[key].append(top)
        if progress:
            progress(step + 1, len(by_user))

    report_models = []
    for key in model_keys:
        flat = np.concatenate(rec_lists[key]) if rec_lists[key] else np.array([], dtype=int)
        slots = max(flat.size, 1)
        shares = {name: float((popularity.group_ids[flat] == g).sum() / slots) for g, name in enumerate(GROUPS)}
        entry = {
            "key": key,
            "label": MODEL_LABELS.get(key, "Fairness-aware hybrid"),
            "lambda": float(key.split("_")[-1]) if key.startswith("fair_hybrid") else (0.0 if key == "hybrid" else None),
            f"precision@{k}": float(np.mean(ranking[key]["precision"])),
            f"recall@{k}": float(np.mean(ranking[key]["recall"])),
            f"f1@{k}": float(np.mean(ranking[key]["f1"])),
            f"ndcg@{k}": float(np.mean(ranking[key]["ndcg"])),
            "intra_list_diversity": float(np.mean(ranking[key]["diversity"])),
            "catalogue_coverage": float(np.count_nonzero(exposure[key]) / n_items),
            "long_tail_exposure": shares["long_tail"],
            "gini": metrics.gini(exposure[key]),
            "avg_popularity": float(popularity.counts[flat].mean()) if flat.size else 0.0,
            "group_exposure": shares,
            "rmse": None,
            "mae": None,
        }
        if key in errors:
            valid = ~np.isnan(errors[key])
            entry["rmse"] = metrics.rmse(errors[key][valid])
            entry["mae"] = metrics.mae(errors[key][valid])
        report_models.append(entry)

    return {
        "meta": {
            "dataset": "MovieLens 100K",
            "k": k,
            "like_threshold": like_threshold,
            "test_ratio": settings.TEST_RATIO,
            "seed": settings.RANDOM_SEED,
            "users_evaluated": users_evaluated,
            "n_train_ratings": int(train_matrix.nnz),
            "n_test_ratings": int(len(test)),
            "n_items": n_items,
            "weights": {"content": weights.content, "user": weights.user, "item": weights.item},
            "rerank_pool": pipeline.rerank_pool,
            "group_sizes": {name: int((popularity.group_ids == g).sum()) for g, name in enumerate(GROUPS)},
            "group_interaction_share": {
                name: float(popularity.counts[popularity.group_ids == g].sum() / popularity.counts.sum())
                for g, name in enumerate(GROUPS)},
            "note_rating_metrics": "Re-ranking does not change rating predictions, so RMSE/MAE are reported for rating-predicting models only.",
        },
        "models": report_models,
    }
