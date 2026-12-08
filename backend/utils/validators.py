"""Request validation helpers. Every function raises ApiError on invalid input."""
from __future__ import annotations

import re

from flask import request

from backend.utils.responses import ApiError

_USERNAME = re.compile(r"^[A-Za-z0-9_]{3,30}$")
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def json_body() -> dict:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ApiError("Request body must be a JSON object.")
    return data


def require_str(data: dict, key: str, max_length: int = 200) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ApiError(f"'{key}' is required.")
    if len(value) > max_length:
        raise ApiError(f"'{key}' is too long.")
    return value.strip()


def validate_registration(data: dict) -> tuple[str, str, str]:
    username = require_str(data, "username", 30)
    email = require_str(data, "email", 120)
    password = data.get("password")
    if not _USERNAME.match(username):
        raise ApiError("Username must be 3-30 characters: letters, numbers or underscore.")
    if not _EMAIL.match(email):
        raise ApiError("Enter a valid email address.")
    if not isinstance(password, str) or not 8 <= len(password) <= 128:
        raise ApiError("Password must be 8-128 characters.")
    return username, email, password


def int_arg(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = request.args.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ApiError(f"'{name}' must be an integer.") from None
    if not minimum <= value <= maximum:
        raise ApiError(f"'{name}' must be between {minimum} and {maximum}.")
    return value


def rating_value(data: dict) -> int:
    value = data.get("rating")
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 5:
        raise ApiError("Rating must be an integer from 1 to 5.")
    return value
