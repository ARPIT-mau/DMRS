"""Personalised recommendations and fairness comparison on top of the loaded pipeline."""
from __future__ import annotations

import sqlite3

from flask import current_app

from backend.services import user_service
from backend.utils.responses import ApiError
from ml_engine.hybrid.hybrid_model import HybridWeights
from ml_engine.recommendation_pipeline import Recommendation


def _pipeline():
    return current_app.extensions["pipeline"]


def _catalogue():
    return current_app.extensions["catalogue"]


def _weights() -> HybridWeights:
    return HybridWeights.from_dict(current_app.config["HYBRID_WEIGHTS"])


def validate_lambda(value: float) -> float:
    if not 0.0 <= value <= 1.0:
        raise ApiError("'lambda' must be between 0 and 1.")
    return value


def _mode(n_ratings: int, genres: list[str]) -> str:
    if n_ratings == 0:
        return "genre_cold_start" if genres else "popularity_cold_start"
    return "personalised"


def _serialise(recs: list[Recommendation]) -> list[dict]:
    catalogue = _catalogue()
    items = []
    for position, rec in enumerate(recs, start=1):
        items.append({
            **catalogue.serialize(rec.item_index),
            "rank": position,
            "conventional_rank": rec.conventional_rank,
            "rank_change": rec.conventional_rank - position,
            "hybrid_score": round(rec.hybrid_score, 4),
            "fair_score": round(rec.fair_score, 4),
            "components": {name: round(value, 4) for name, value in rec.components.items()},
        })
    return items


def _stats(items: list[dict]) -> dict:
    n = max(len(items), 1)
    return {
        "long_tail_share": sum(i["popularity_group"] == "long_tail" for i in items) / n,
        "popular_share": sum(i["popularity_group"] == "popular" for i in items) / n,
        "avg_interactions": sum(i["rating_count"] for i in items) / n,
        "avg_popularity_score": sum(i["popularity_score"] for i in items) / n,
    }


def _context(db: sqlite3.Connection, user_id: int, lam: float | None):
    rated = user_service.get_ratings(db, user_id)
    prefs = user_service.get_preferences(db, user_id)
    vector = _pipeline().vector_from_ratings({int(k): float(v) for k, v in rated.items()})
    signals = _pipeline().user_signals(vector, genres=prefs["favourite_genres"])
    effective = validate_lambda(prefs["fairness_lambda"] if lam is None else lam)
    return vector, prefs, signals, effective


def recommend(db: sqlite3.Connection, user_id: int, k: int, lam: float | None) -> dict:
    vector, prefs, signals, effective = _context(db, user_id, lam)
    recs = _pipeline().recommend(vector, k, effective, _weights(), signals=signals)
    items = user_service.annotate(db, user_id, _serialise(recs))
    return {"lambda": effective, "k": k, "n_ratings": signals.n_ratings,
            "mode": _mode(signals.n_ratings, prefs["favourite_genres"]), "items": items}


def compare(db: sqlite3.Connection, user_id: int, k: int, lam: float | None) -> dict:
    vector, prefs, signals, effective = _context(db, user_id, lam)
    pipeline, weights = _pipeline(), _weights()
    conventional = user_service.annotate(
        db, user_id, _serialise(pipeline.recommend(vector, k, 0.0, weights, signals=signals)))
    fair = user_service.annotate(
        db, user_id, _serialise(pipeline.recommend(vector, k, effective, weights, signals=signals)))
    fair_ids = {i["id"] for i in fair}
    conventional_ids = {i["id"] for i in conventional}
    for item in conventional:
        item["kept_in_fair"] = item["id"] in fair_ids
    for item in fair:
        item["new_in_fair"] = item["id"] not in conventional_ids
    return {
        "lambda": effective, "k": k, "n_ratings": signals.n_ratings,
        "mode": _mode(signals.n_ratings, prefs["favourite_genres"]),
        "conventional": conventional, "fair": fair,
        "summary": {"conventional": _stats(conventional), "fair": _stats(fair),
                    "overlap": len(fair_ids & conventional_ids)},
    }


def similar_movies(movie_id: int, k: int, method: str) -> list[dict]:
    pipeline, catalogue = _pipeline(), _catalogue()
    index = catalogue.index_of(movie_id)
    try:
        pairs = pipeline.similar_items(index, k, method)
    except ValueError as exc:
        raise ApiError(str(exc)) from None
    return [{**catalogue.serialize(i), "similarity": round(score, 4)} for i, score in pairs]
