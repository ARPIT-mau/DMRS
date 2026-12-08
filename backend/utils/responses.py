"""Consistent JSON envelope and error type for every API response."""
from __future__ import annotations

from flask import jsonify


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400, code: str = "bad_request"):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code


def ok(data=None, status: int = 200, **meta):
    body = {"success": True, "data": data}
    if meta:
        body["meta"] = meta
    return jsonify(body), status


def fail(message: str, status: int = 400, code: str = "bad_request"):
    return jsonify({"success": False, "error": {"code": code, "message": message}}), status
