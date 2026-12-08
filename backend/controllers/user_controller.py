from flask import current_app

from backend.database.db import get_db
from backend.services import user_service
from backend.utils import validators
from backend.utils.auth import login_required
from backend.utils.responses import ApiError, ok


@login_required
def summary(user_id: int):
    return ok(user_service.summary(get_db(), user_id))


@login_required
def get_preferences(user_id: int):
    return ok({**user_service.get_preferences(get_db(), user_id),
               "allowed_lambdas": list(current_app.config["FAIRNESS_LAMBDAS"])})


@login_required
def update_preferences(user_id: int):
    data = validators.json_body()
    genres = user_service.validate_genres(data.get("favourite_genres", []))
    lam = data.get("fairness_lambda", current_app.config["DEFAULT_LAMBDA"])
    if isinstance(lam, bool) or not isinstance(lam, (int, float)) or not 0 <= lam <= 1:
        raise ApiError("'fairness_lambda' must be a number between 0 and 1.")
    return ok(user_service.set_preferences(get_db(), user_id, genres, float(lam)))


@login_required
def list_ratings(user_id: int):
    return ok(user_service.list_rated_movies(get_db(), user_id, validators.int_arg("limit", 50, 1, 500)))


@login_required
def put_rating(user_id: int, movie_id: int):
    rating = validators.rating_value(validators.json_body())
    user_service.set_rating(get_db(), user_id, movie_id, rating)
    return ok({"movie_id": movie_id, "rating": rating})


@login_required
def delete_rating(user_id: int, movie_id: int):
    user_service.delete_rating(get_db(), user_id, movie_id)
    return ok({"movie_id": movie_id, "rating": None})


@login_required
def list_watchlist(user_id: int):
    return ok(user_service.list_watchlist(get_db(), user_id))


@login_required
def add_watchlist(user_id: int, movie_id: int):
    user_service.add_to_watchlist(get_db(), user_id, movie_id)
    return ok({"movie_id": movie_id, "in_watchlist": True})


@login_required
def remove_watchlist(user_id: int, movie_id: int):
    user_service.remove_from_watchlist(get_db(), user_id, movie_id)
    return ok({"movie_id": movie_id, "in_watchlist": False})
