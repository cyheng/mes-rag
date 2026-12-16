"""Thread-safe PostgreSQL/ParadeDB connection pool with non-blocking async helper (Windows & Linux safe)."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, TypeVar

import psycopg
from psycopg_pool import ConnectionPool

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

T = TypeVar("T")

_pool_lock = threading.Lock()
_pool: ConnectionPool | None = None
_pool_dsn: str | None = None


def init_db_pool(
    dsn: str | None = None,
    min_size: int | None = None,
    max_size: int | None = None,
) -> ConnectionPool:
    """Initialize (or return existing) shared psycopg3 ConnectionPool."""
    global _pool, _pool_dsn
    settings = get_settings()
    target_dsn = dsn or settings.psycopg_dsn
    eff_min = min_size if min_size is not None else settings.db_pool_min_size
    eff_max = max_size if max_size is not None else settings.db_pool_max_size

    with _pool_lock:
        if _pool is not None and not _pool.closed:
            if _pool_dsn == target_dsn:
                return _pool
            # DSN changed: close old pool before creating a new one
            try:
                _pool.close()
            except Exception as exc:
                logger.warning("Closing previous DB pool failed during DSN switch: %s", exc)
            _pool = None

        pool = ConnectionPool(
            conninfo=target_dsn,
            min_size=max(1, eff_min),
            max_size=max(eff_min, eff_max),
            max_idle=300.0,
            check=ConnectionPool.check_connection,
            kwargs={"connect_timeout": 5},
            open=True,
        )
        _pool = pool
        _pool_dsn = target_dsn
        return _pool


def get_db_pool(dsn: str | None = None) -> ConnectionPool:
    """Return the active ConnectionPool, lazily initializing it on first use."""
    global _pool, _pool_dsn
    if _pool is not None and not _pool.closed and (dsn is None or dsn == _pool_dsn):
        return _pool
    return init_db_pool(dsn=dsn)


def close_db_pool() -> None:
    """Synchronously close the shared ConnectionPool."""
    global _pool, _pool_dsn
    with _pool_lock:
        if _pool is not None:
            try:
                _pool.close(timeout=2.0)
            finally:
                _pool = None
                _pool_dsn = None


async def aclose_db_pool() -> None:
    """Non-blocking close for FastAPI lifespan / ARQ worker shutdown."""
    await asyncio.to_thread(close_db_pool)


@contextmanager
def db_connection(dsn: str | None = None, autocommit: bool = False) -> Iterator[psycopg.Connection]:
    """Borrow a pooled psycopg3 connection. Works safely across threads and event loops."""
    pool = get_db_pool(dsn)
    with pool.connection() as conn:
        if autocommit:
            conn.autocommit = True
            try:
                yield conn
            finally:
                try:
                    conn.autocommit = False
                except Exception as exc:
                    logger.debug("Failed to reset autocommit on DB connection: %s", exc)
        else:
            yield conn


async def run_db(fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Run a pooled DB callable off the asyncio event loop so concurrent requests never block."""
    return await asyncio.to_thread(fn, *args, **kwargs)
