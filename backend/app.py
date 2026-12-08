"""Flask application factory:  python -m backend.app"""
from __future__ import annotations

import json
import logging
import mimetypes

from flask import Flask, request, send_from_directory
from werkzeug.exceptions import HTTPException

from backend.config import Config
from backend.database.db import init_db
from backend.routes.api import api
from backend.services.movie_service import MovieCatalogue
from backend.utils.responses import ApiError, fail
from ml_engine.recommendation_pipeline import RecommendationPipeline

mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")

log = logging.getLogger("fairflix")


def create_app(overrides: dict | None = None) -> Flask:
    config = Config()
    app = Flask(__name__, static_folder=None)
    app.config.from_object(config)
    app.config.update(overrides or {})

    init_db(app)
    _load_models(app)
    app.register_blueprint(api)
    _register_hooks(app)
    _register_frontend(app)
    return app


def _load_models(app: Flask) -> None:
    """Load saved artifacts once at startup; nothing is retrained per request."""
    model_path = app.config["MODEL_PATH"]
    if not model_path.exists():
        raise RuntimeError(f"Model artifact not found at {model_path}. Run `python -m ml_engine.train` first.")
    pipeline = RecommendationPipeline.load(model_path)
    app.extensions["pipeline"] = pipeline
    app.extensions["catalogue"] = MovieCatalogue(pipeline)
    evaluation_path = app.config["EVALUATION_PATH"]
    app.extensions["evaluation"] = (
        json.loads(evaluation_path.read_text(encoding="utf-8")) if evaluation_path.exists() else None)


def _register_hooks(app: Flask) -> None:
    @app.before_request
    def require_csrf_header():
        # A custom header cannot be sent cross-site without a CORS preflight, which we never allow.
        if request.path.startswith("/api/") and request.method in ("POST", "PUT", "DELETE"):
            if request.headers.get("X-Requested-With") != "FairFlix":
                return fail("Missing X-Requested-With header.", 403, "forbidden")

    @app.after_request
    def no_store_api(response):
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(ApiError)
    def handle_api_error(error: ApiError):
        return fail(error.message, error.status, error.code)

    @app.errorhandler(404)
    def handle_not_found(_):
        if request.path.startswith("/api/"):
            return fail("Endpoint not found.", 404, "not_found")
        return send_from_directory(app.config["FRONTEND_DIR"], "index.html"), 404

    @app.errorhandler(405)
    def handle_method(_):
        return fail("Method not allowed.", 405, "method_not_allowed")

    @app.errorhandler(Exception)
    def handle_unexpected(error: Exception):
        if isinstance(error, HTTPException):
            return fail(error.description or error.name, error.code or 500, "http_error")
        log.exception("Unhandled error")
        return fail("Something went wrong on our side.", 500, "internal_error")


def _register_frontend(app: Flask) -> None:
    root = app.config["FRONTEND_DIR"]

    @app.get("/")
    def landing():
        return send_from_directory(root, "index.html")

    @app.get("/<path:filename>")
    def static_files(filename: str):
        return send_from_directory(root, filename)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    application = create_app()
    application.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
