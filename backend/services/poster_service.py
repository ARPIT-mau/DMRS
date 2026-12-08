"""Optional poster lookup via TMDB (needs TMDB_API_KEY); results are cached in SQLite."""
from __future__ import annotations

import json
import re
import sqlite3
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from flask import current_app

IMAGE_BASE = "https://image.tmdb.org/t/p/w342"


def enabled() -> bool:
    return bool(current_app.config.get("TMDB_API_KEY"))


def _search(title: str, year: int) -> str | None:
    base_title = re.sub(r"\s*\(.*?\)", "", title).strip()
    params = {"api_key": current_app.config["TMDB_API_KEY"], "query": base_title, "year": year}
    try:
        with urlopen(f"https://api.themoviedb.org/3/search/movie?{urlencode(params)}", timeout=5) as response:
            results = json.load(response).get("results", [])
    except (URLError, TimeoutError, ValueError, OSError):
        return None
    for result in results:
        if result.get("poster_path"):
            return IMAGE_BASE + result["poster_path"]
    return ""  # searched, nothing found: cache the miss


def poster_url(db: sqlite3.Connection, movie: dict) -> str | None:
    if not enabled():
        return None
    row = db.execute("SELECT url FROM posters WHERE movie_id = ?", (movie["id"],)).fetchone()
    if row is not None:
        return row["url"] or None
    url = _search(movie["title"], movie["year"])
    if url is None:  # network failure: do not cache
        return None
    db.execute("INSERT OR REPLACE INTO posters (movie_id, url) VALUES (?, ?)", (movie["id"], url))
    db.commit()
    return url or None
