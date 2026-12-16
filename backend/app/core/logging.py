"""Unified structured logging configuration for FastAPI, ARQ workers, and background services."""

from __future__ import annotations

import logging
import os
import sys

_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_CONFIGURED = False


def setup_logging(level: str | None = None) -> None:
    """Configure root stdout logger idempotently so all backend modules share consistent formatting."""
    global _CONFIGURED
    raw_level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    log_level = getattr(logging, raw_level, logging.INFO)
    root = logging.getLogger()

    if not _CONFIGURED:
        # Attach a stdout handler if none has been attached by the app yet
        has_stream = any(
            isinstance(h, logging.StreamHandler) and getattr(h, "stream", None) in (sys.stdout, sys.stderr)
            for h in root.handlers
        )
        if not has_stream:
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(logging.Formatter(_LOG_FORMAT))
            root.addHandler(handler)
        _CONFIGURED = True

    root.setLevel(log_level)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
