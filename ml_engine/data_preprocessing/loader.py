"""Load and clean the MovieLens 100K files and derive text features."""
from __future__ import annotations

import re
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from ml_engine import settings

GENRES = [
    "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery",
    "Romance", "Sci-Fi", "Thriller", "War", "Western",
]
_YEAR_RE = re.compile(r"\s*\((\d{4})\)\s*$")
_ARTICLE_RE = re.compile(r"^(.*?), (The|A|An)(\s*\(.*\))?$")


def dataset_dir(raw_dir: Path = settings.RAW_DIR) -> Path:
    return Path(raw_dir) / settings.DATASET_DIRNAME


def download_dataset(raw_dir: Path = settings.RAW_DIR) -> Path:
    """Download and extract MovieLens 100K with normal TLS verification."""
    target = dataset_dir(raw_dir)
    if (target / "u.data").exists():
        return target
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "ml-100k.zip"
    if not archive.exists():
        with urlopen(settings.DATASET_URL, timeout=60) as response:
            archive.write_bytes(response.read())
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(raw_dir)
    return target


def load_ratings(directory: Path) -> pd.DataFrame:
    ratings = pd.read_csv(
        Path(directory) / "u.data", sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"], engine="python",
    )
    ratings = ratings.dropna(subset=["user_id", "item_id", "rating"])
    ratings = ratings[ratings["rating"].between(1, 5)]
    ratings = ratings.sort_values("timestamp").drop_duplicates(["user_id", "item_id"], keep="last")
    ratings = ratings.astype({"user_id": int, "item_id": int, "rating": float})
    return ratings.sort_values(["user_id", "item_id"]).reset_index(drop=True)


def _display_title(raw_title: str) -> str:
    title = _YEAR_RE.sub("", str(raw_title)).strip()
    match = _ARTICLE_RE.match(title)
    if match:
        main, article, rest = match.group(1), match.group(2), match.group(3) or ""
        title = f"{article} {main}{rest}"
    return title


def load_movies(directory: Path) -> pd.DataFrame:
    """Return one cleaned row per movie with genres, year and text features."""
    columns = ["item_id", "raw_title", "release_date", "video_release_date", "imdb_url"] + GENRES
    movies = pd.read_csv(Path(directory) / "u.item", sep="|", names=columns, encoding="latin-1")

    movies[GENRES] = movies[GENRES].fillna(0).astype(int)
    movies["imdb_url"] = movies["imdb_url"].fillna("")
    movies["raw_title"] = movies["raw_title"].fillna("unknown").astype(str).str.strip()

    # Year: release date first, then the title suffix, then the catalogue median.
    release = pd.to_datetime(movies["release_date"], format="%d-%b-%Y", errors="coerce")
    title_year = pd.to_numeric(movies["raw_title"].str.extract(_YEAR_RE.pattern)[0], errors="coerce")
    year = release.dt.year.fillna(title_year)
    movies["year_imputed"] = year.isna()
    movies["year"] = year.fillna(year.median()).astype(int)

    movies["title"] = movies["raw_title"].map(_display_title)
    no_genre = movies[GENRES].sum(axis=1) == 0
    movies.loc[no_genre, "unknown"] = 1
    movies["genres"] = movies[GENRES].apply(lambda row: [g for g in GENRES if row[g] == 1], axis=1)
    movies["genre_text"] = movies.apply(_genre_text, axis=1)
    movies["title_text"] = movies["title"].str.lower().str.replace(r"[^a-z\s]", " ", regex=True)

    keep = ["item_id", "title", "year", "year_imputed", "imdb_url", "genres", "genre_text", "title_text"]
    return movies[keep].sort_values("item_id").reset_index(drop=True)


def _genre_text(row: pd.Series) -> str:
    tokens = [f"genre_{re.sub(r'[^a-z]', '', g.lower())}" for g in row["genres"]]
    tokens.append(f"decade_{(int(row['year']) // 10) * 10}s")
    return " ".join(tokens)


def save_processed(movies: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame,
                   out_dir: Path = settings.PROCESSED_DIR) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    movies.assign(genres=movies["genres"].map("|".join)).to_csv(out_dir / "movies.csv", index=False)
    train.to_csv(out_dir / "train.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
