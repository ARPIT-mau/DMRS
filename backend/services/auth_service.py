"""Registration, credential checking and user lookup."""
from __future__ import annotations

import sqlite3

from werkzeug.security import check_password_hash, generate_password_hash

from backend.utils.responses import ApiError

_DUMMY_HASH = generate_password_hash("fairflix-timing-equaliser")


def register(db: sqlite3.Connection, username: str, email: str, password: str) -> dict:
    try:
        cursor = db.execute(
            "INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)",
            (username, email, generate_password_hash(password)),
        )
        db.execute("INSERT INTO preferences (user_id) VALUES (?)", (cursor.lastrowid,))
        db.commit()
    except sqlite3.IntegrityError:
        db.rollback()
        raise ApiError("That username or email is already registered.", 409, "conflict") from None
    return get_user(db, cursor.lastrowid)


def authenticate(db: sqlite3.Connection, identifier: str, password: str) -> dict:
    row = db.execute(
        "SELECT id, password_hash FROM users WHERE username = ? OR email = ?", (identifier, identifier)
    ).fetchone()
    # Always verify a hash so that unknown users cost the same time as wrong passwords.
    valid = check_password_hash(row["password_hash"] if row else _DUMMY_HASH, password)
    if not row or not valid:
        raise ApiError("Incorrect username or password.", 401, "invalid_credentials")
    return get_user(db, row["id"])


def get_user(db: sqlite3.Connection, user_id: int) -> dict:
    row = db.execute("SELECT id, username, email, created_at FROM users WHERE id = ?", (user_id,)).fetchone()
    if row is None:
        raise ApiError("User not found.", 404, "not_found")
    return dict(row)
