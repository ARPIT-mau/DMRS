"""Application configuration, driven by environment variables (optionally a .env file)."""
from __future__ import annotations

import os
import secrets
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT_DIR / ".env")


def _path(name: str, default: str) -> Path:
    path = Path(os.environ.get(name) or default)
    return path if path.is_absolute() else ROOT_DIR / path


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
    DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1"
    HOST = os.environ.get("HOST", "127.0.0.1")
    PORT = int(os.environ.get("PORT", "5000"))

    DATABASE_PATH = _path("DATABASE_PATH", "data/fairflix.db")
    MODEL_PATH = _path("MODEL_PATH", "models/pipeline.joblib")
    EVALUATION_PATH = _path("EVALUATION_PATH", "models/evaluation.json")
    FRONTEND_DIR = ROOT_DIR / "frontend"

    HYBRID_WEIGHTS = {
        "content": float(os.environ.get("HYBRID_WEIGHT_CONTENT", "0.2")),
        "user": float(os.environ.get("HYBRID_WEIGHT_USER", "0.3")),
        "item": float(os.environ.get("HYBRID_WEIGHT_ITEM", "0.5")),
    }
    FAIRNESS_LAMBDAS = (0.0, 0.1, 0.2, 0.3, 0.5)
    DEFAULT_LAMBDA = 0.2
    TMDB_API_KEY = os.environ.get("TMDB_API_KEY", "")

    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    PERMANENT_SESSION_LIFETIME = 60 * 60 * 24 * 14
    SEND_FILE_MAX_AGE_DEFAULT = 0
    JSON_SORT_KEYS = False
