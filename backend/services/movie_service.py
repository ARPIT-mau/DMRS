"""Movie catalogue queries over the trained pipeline's movie table and popularity stats."""
from __future__ import annotations

import numpy as np

from backend.utils.responses import ApiError
from ml_engine.data_preprocessing.loader import GENRES
from ml_engine.debiasing.popularity import GROUPS
from ml_engine.recommendation_pipeline import RecommendationPipeline

SORTS = ("popularity", "rating", "year", "title")


class MovieCatalogue:
    def __init__(self, pipeline: RecommendationPipeline):
        self.pipeline = pipeline
        movies = pipeline.movies
        self.titles = movies["title"].tolist()
        self.titles_lower = np.array([t.lower() for t in self.titles])
        self.years = movies["year"].to_numpy()
        self.genres = movies["genres"].tolist()
        self.imdb_urls = movies["imdb_url"].tolist()
        self.ids = pipeline.items.ids
        self.id_to_index = {int(i): n for n, i in enumerate(self.ids)}
        popularity = pipeline.popularity
        self.counts = popularity.counts
        self.mean_rating = popularity.mean_rating
        self.group_ids = popularity.group_ids
        self.normalized_pop = popularity.normalized

    def index_of(self, movie_id: int) -> int:
        try:
            return self.id_to_index[int(movie_id)]
        except KeyError:
            raise ApiError("Movie not found.", 404, "not_found") from None

    def serialize(self, index: int) -> dict:
        count = int(self.counts[index])
        return {
            "id": int(self.ids[index]),
            "title": self.titles[index],
            "year": int(self.years[index]),
            "genres": self.genres[index],
            "imdb_url": self.imdb_urls[index] or None,
            "avg_rating": round(float(self.mean_rating[index]), 2) if count else None,
            "rating_count": count,
            "popularity_group": GROUPS[int(self.group_ids[index])],
            "popularity_score": round(float(self.normalized_pop[index]), 4),
        }

    def get(self, movie_id: int) -> dict:
        return self.serialize(self.index_of(movie_id))

    def search(self, q: str, genre: str, decade: int | None, group: str, sort: str,
               min_ratings: int, page: int, per_page: int) -> tuple[list[dict], int]:
        if genre and genre not in GENRES:
            raise ApiError("Unknown genre.")
        if group and group not in GROUPS:
            raise ApiError("Unknown popularity group.")
        if sort not in SORTS:
            raise ApiError(f"Sort must be one of: {', '.join(SORTS)}.")

        mask = self.counts >= min_ratings
        if q:
            mask &= np.char.find(self.titles_lower, q.lower()) >= 0
        if genre:
            mask &= np.array([genre in g for g in self.genres])
        if decade is not None:
            mask &= (self.years // 10) * 10 == decade
        if group:
            mask &= self.group_ids == GROUPS.index(group)

        selected = np.flatnonzero(mask)
        if sort == "popularity":
            order = np.lexsort((selected, -self.counts[selected]))
        elif sort == "rating":
            order = np.lexsort((-self.counts[selected], -self.mean_rating[selected]))
        elif sort == "year":
            order = np.lexsort((selected, -self.years[selected]))
        else:
            order = np.argsort(self.titles_lower[selected], kind="stable")
        selected = selected[order]
        start = (page - 1) * per_page
        return [self.serialize(int(i)) for i in selected[start:start + per_page]], int(selected.size)

    def meta(self) -> dict:
        decades = sorted({int(y) // 10 * 10 for y in self.years})
        return {
            "genres": [g for g in GENRES if any(g in item for item in self.genres)],
            "decades": decades,
            "groups": list(GROUPS),
            "sorts": list(SORTS),
            "total_movies": len(self.ids),
        }
