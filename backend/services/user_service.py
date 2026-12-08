"""Ratings, watchlist, preferences and profile summary stored in SQLite."""
from __future__ import annotations

import sqlite3
from collections import defaultdict

from flask import current_app

from backend.services.movie_service import MovieCatalogue
from backend.utils.responses import ApiError
from ml_engine.data_preprocessing.loader import GENRES


def _catalogue() -> MovieCatalogue:
    return current_app.extensions["catalogue"]


# ------------------------------------------------------------------ ratings
def get_ratings(db: sqlite3.Connection, user_id: int) -> dict[int, int]:
    rows = db.execute("SELECT movie_id, rating FROM ratings WHERE user_id = ?", (user_id,)).fetchall()
    return {r["movie_id"]: r["rating"] for r in rows}


def set_rating(db: sqlite3.Connection, user_id: int, movie_id: int, rating: int) -> None:
    _catalogue().index_of(movie_id)
    db.execute(
        "INSERT INTO ratings (user_id, movie_id, rating) VALUES (?, ?, ?) "
        "ON CONFLICT(user_id, movie_id) DO UPDATE SET rating = excluded.rating, updated_at = CURRENT_TIMESTAMP",
        (user_id, movie_id, rating),
    )
    db.commit()


def delete_rating(db: sqlite3.Connection, user_id: int, movie_id: int) -> None:
    db.execute("DELETE FROM ratings WHERE user_id = ? AND movie_id = ?", (user_id, movie_id))
    db.commit()


def list_rated_movies(db: sqlite3.Connection, user_id: int, limit: int) -> list[dict]:
    rows = db.execute(
        "SELECT movie_id, rating, updated_at FROM ratings WHERE user_id = ? "
        "ORDER BY updated_at DESC, rowid DESC LIMIT ?", (user_id, limit)).fetchall()
    catalogue = _catalogue()
    return [{**catalogue.get(r["movie_id"]), "user_rating": r["rating"], "rated_at": r["updated_at"]} for r in rows]


# ---------------------------------------------------------------- watchlist
def get_watchlist_ids(db: sqlite3.Connection, user_id: int) -> set[int]:
    rows = db.execute("SELECT movie_id FROM watchlist WHERE user_id = ?", (user_id,)).fetchall()
    return {r["movie_id"] for r in rows}


def add_to_watchlist(db: sqlite3.Connection, user_id: int, movie_id: int) -> None:
    _catalogue().index_of(movie_id)
    db.execute("INSERT OR IGNORE INTO watchlist (user_id, movie_id) VALUES (?, ?)", (user_id, movie_id))
    db.commit()


def remove_from_watchlist(db: sqlite3.Connection, user_id: int, movie_id: int) -> None:
    db.execute("DELETE FROM watchlist WHERE user_id = ? AND movie_id = ?", (user_id, movie_id))
    db.commit()


def list_watchlist(db: sqlite3.Connection, user_id: int) -> list[dict]:
    rows = db.execute(
        "SELECT movie_id, added_at FROM watchlist WHERE user_id = ? ORDER BY added_at DESC, rowid DESC",
        (user_id,)).fetchall()
    ratings = get_ratings(db, user_id)
    catalogue = _catalogue()
    return [{**catalogue.get(r["movie_id"]), "added_at": r["added_at"],
             "user_rating": ratings.get(r["movie_id"]), "in_watchlist": True} for r in rows]


def annotate(db: sqlite3.Connection, user_id: int | None, movies: list[dict]) -> list[dict]:
    """Attach the signed-in user's rating and watchlist flag to serialised movies."""
    if user_id is None:
        return movies
    ratings = get_ratings(db, user_id)
    watchlist = get_watchlist_ids(db, user_id)
    for movie in movies:
        movie["user_rating"] = ratings.get(movie["id"])
        movie["in_watchlist"] = movie["id"] in watchlist
    return movies


# -------------------------------------------------------------- preferences
def get_preferences(db: sqlite3.Connection, user_id: int) -> dict:
    row = db.execute("SELECT favourite_genres, fairness_lambda FROM preferences WHERE user_id = ?",
                     (user_id,)).fetchone()
    if row is None:
        db.execute("INSERT INTO preferences (user_id) VALUES (?)", (user_id,))
        db.commit()
        return get_preferences(db, user_id)
    genres = [g for g in row["favourite_genres"].split("|") if g]
    return {"favourite_genres": genres, "fairness_lambda": row["fairness_lambda"]}


def set_preferences(db: sqlite3.Connection, user_id: int, genres: list[str], fairness_lambda: float) -> dict:
    get_preferences(db, user_id)
    db.execute("UPDATE preferences SET favourite_genres = ?, fairness_lambda = ? WHERE user_id = ?",
               ("|".join(genres), fairness_lambda, user_id))
    db.commit()
    return get_preferences(db, user_id)


def validate_genres(genres) -> list[str]:
    if not isinstance(genres, list) or not all(isinstance(g, str) for g in genres):
        raise ApiError("'favourite_genres' must be a list of genre names.")
    unknown = [g for g in genres if g not in GENRES]
    if unknown:
        raise ApiError(f"Unknown genres: {', '.join(unknown)}.")
    return list(dict.fromkeys(genres))


# ------------------------------------------------------------------ summary
def summary(db: sqlite3.Connection, user_id: int) -> dict:
    ratings = get_ratings(db, user_id)
    catalogue = _catalogue()
    by_genre: dict[str, list[int]] = defaultdict(list)
    group_counts: dict[str, int] = defaultdict(int)
    for movie_id, rating in ratings.items():
        index = catalogue.index_of(movie_id)
        for genre in catalogue.genres[index]:
            by_genre[genre].append(rating)
        group_counts[catalogue.serialize(index)["popularity_group"]] += 1
    genre_profile = sorted(
        ({"genre": g, "count": len(v), "avg_rating": round(sum(v) / len(v), 2)} for g, v in by_genre.items()),
        key=lambda x: (-x["count"], x["genre"]))
    return {
        "rating_count": len(ratings),
        "watchlist_count": len(get_watchlist_ids(db, user_id)),
        "avg_rating": round(sum(ratings.values()) / len(ratings), 2) if ratings else None,
        "genre_profile": genre_profile[:8],
        "popularity_mix": {g: group_counts.get(g, 0) for g in ("popular", "medium", "long_tail")},
    }
