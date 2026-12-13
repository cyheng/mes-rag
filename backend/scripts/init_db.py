"""Idempotent database schema initializer for ParadeDB."""

from __future__ import annotations

import sys
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.config import get_settings


def main() -> None:
    settings = get_settings()
    migrations_dir = Path(__file__).resolve().parents[1] / "migrations"
    sql_files = sorted(migrations_dir.glob("*.sql"))
    with psycopg.connect(settings.psycopg_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            for sql_path in sql_files:
                sql = sql_path.read_text(encoding="utf-8")
                cur.execute(sql)
                print(f"[OK] Applied {sql_path.name} to {settings.database_url.split('@')[-1]}")


if __name__ == "__main__":
    main()
