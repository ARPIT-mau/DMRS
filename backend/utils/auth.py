"""Session-based authentication decorator."""
from __future__ import annotations

from functools import wraps

from flask import session

from backend.utils.responses import ApiError


def current_user_id() -> int | None:
    return session.get("user_id")


def login_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        user_id = current_user_id()
        if user_id is None:
            raise ApiError("Please sign in to continue.", 401, "unauthenticated")
        return view(user_id, *args, **kwargs)
    return wrapper
