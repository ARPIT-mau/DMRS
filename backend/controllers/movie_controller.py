from flask import current_app, request

from backend.database.db import get_db
from backend.services import poster_service, recommendation_service, user_service
from backend.utils.auth import current_user_id
from backend.utils.responses import ApiError, ok
from backend.utils.validators import int_arg


def _catalogue():
    return current_app.extensions["catalogue"]


def meta():
    return ok({**_catalogue().meta(), "posters_enabled": poster_service.enabled()})


def list_movies():
    page = int_arg("page", 1, 1, 10_000)
    per_page = int_arg("per_page", 24, 1, 60)
    decade_raw = request.args.get("decade")
    decade = int_arg("decade", 0, 1900, 2000) if decade_raw else None
    movies, total = _catalogue().search(
        q=request.args.get("q", "").strip()[:100],
        genre=request.args.get("genre", ""),
        decade=decade,
        group=request.args.get("group", ""),
        sort=request.args.get("sort", "popularity"),
        min_ratings=int_arg("min_ratings", 0, 0, 10_000),
        page=page, per_page=per_page,
    )
    movies = user_service.annotate(get_db(), current_user_id(), movies)
    return ok(movies, page=page, per_page=per_page, total=total, pages=max(1, -(-total // per_page)))


def get_movie(movie_id: int):
    movie = _catalogue().get(movie_id)
    return ok(user_service.annotate(get_db(), current_user_id(), [movie])[0])


def similar(movie_id: int):
    k = int_arg("k", 10, 1, 30)
    movies = recommendation_service.similar_movies(movie_id, k, request.args.get("method", "content"))
    return ok(user_service.annotate(get_db(), current_user_id(), movies), method=request.args.get("method", "content"))


def poster(movie_id: int):
    movie = _catalogue().get(movie_id)
    return ok({"url": poster_service.poster_url(get_db(), movie)})
