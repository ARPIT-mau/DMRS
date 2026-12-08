from flask import current_app, request

from backend.database.db import get_db
from backend.services import recommendation_service
from backend.utils.auth import login_required
from backend.utils.responses import ApiError, ok
from backend.utils.validators import int_arg


def _lambda_arg() -> float | None:
    raw = request.args.get("lambda")
    if raw in (None, ""):
        return None
    try:
        return float(raw)
    except ValueError:
        raise ApiError("'lambda' must be a number.") from None


@login_required
def recommendations(user_id: int):
    return ok(recommendation_service.recommend(get_db(), user_id, int_arg("k", 10, 1, 50), _lambda_arg()))


@login_required
def compare(user_id: int):
    return ok(recommendation_service.compare(get_db(), user_id, int_arg("k", 10, 1, 50), _lambda_arg()))


def fairness_results():
    report = current_app.extensions.get("evaluation")
    if report is None:
        raise ApiError("No evaluation results yet. Run `python -m ml_engine.train`.", 404, "not_found")
    return ok(report)


def fairness_config():
    return ok({"lambdas": list(current_app.config["FAIRNESS_LAMBDAS"]),
               "weights": current_app.config["HYBRID_WEIGHTS"],
               "default_lambda": current_app.config["DEFAULT_LAMBDA"]})
