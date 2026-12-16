"""Shared PostgreSQL compatibility helpers and domain exceptions for repositories."""

from __future__ import annotations

from typing import Any

import psycopg


class RecordNotFoundError(LookupError):
    """Raised when a requested database record does not exist."""


class InvalidStateError(ValueError):
    """Raised when a database record is not in a valid state for the requested operation."""


def is_undefined_column(exc: Exception) -> bool:
    if (
        isinstance(exc, psycopg.errors.UndefinedColumn)
        or getattr(exc, "sqlstate", None) == "42703"
        or exc.__class__.__name__ == "UndefinedColumn"
    ):
        return True
    msg = str(exc).lower()
    return "source" in msg and "column" in msg and ("does not exist" in msg or "undefined" in msg)


def rollback_quietly(conn: Any) -> None:
    rollback = getattr(conn, "rollback", None)
    if callable(rollback):
        rollback()
