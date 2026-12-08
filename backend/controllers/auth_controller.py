from flask import session

from backend.database.db import get_db
from backend.services import auth_service
from backend.utils import validators
from backend.utils.auth import current_user_id
from backend.utils.responses import ApiError, ok


def register():
    username, email, password = validators.validate_registration(validators.json_body())
    user = auth_service.register(get_db(), username, email, password)
    session.clear()
    session.permanent = True
    session["user_id"] = user["id"]
    return ok(user, 201)


def login():
    data = validators.json_body()
    user = auth_service.authenticate(
        get_db(), validators.require_str(data, "identifier", 120), validators.require_str(data, "password", 128))
    session.clear()
    session.permanent = True
    session["user_id"] = user["id"]
    return ok(user)


def logout():
    session.clear()
    return ok({"signed_out": True})


def me():
    user_id = current_user_id()
    if user_id is None:
        raise ApiError("Not signed in.", 401, "unauthenticated")
    try:
        return ok(auth_service.get_user(get_db(), user_id))
    except ApiError:
        session.clear()
        raise ApiError("Not signed in.", 401, "unauthenticated") from None
