"""Idempotent database migration runner for ParadeDB with `schema_migrations` version tracking."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.core.config import get_settings

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"

_CREATE_VERSION_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    filename    VARCHAR(255) PRIMARY KEY,
    sha256      CHAR(64) NOT NULL,
    applied_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply or inspect ParadeDB SQL migrations.")
    parser.add_argument("--status", action="store_true", help="Print applied and pending migration status without modifying DB")
    args = parser.parse_args()

    settings = get_settings()
    sql_files = sorted(MIGRATIONS_DIR.glob("*.sql"))
    if not sql_files:
        raise FileNotFoundError(f"No migration SQL files found in {MIGRATIONS_DIR}")

    with psycopg.connect(settings.psycopg_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(_CREATE_VERSION_TABLE_SQL)
            cur.execute("SELECT filename, sha256, applied_at FROM schema_migrations ORDER BY filename ASC;")
            applied: dict[str, tuple[str, str]] = {r[0]: (r[1], r[2].isoformat()) for r in cur.fetchall()}

            if args.status:
                for sql_path in sql_files:
                    sql_text = sql_path.read_text(encoding="utf-8")
                    digest = _sha256_text(sql_text)
                    if sql_path.name in applied:
                        prev_hash, ts = applied[sql_path.name]
                        drift = " (CHECKSUM CHANGED)" if prev_hash != digest else ""
                        print(f"[APPLIED] {sql_path.name} @ {ts}{drift}")
                    else:
                        print(f"[PENDING] {sql_path.name}")
                return

            applied_count = 0
            for sql_path in sql_files:
                sql_text = sql_path.read_text(encoding="utf-8")
                digest = _sha256_text(sql_text)
                if sql_path.name in applied and applied[sql_path.name][0] == digest:
                    print(f"[SKIP] Already applied: {sql_path.name}")
                    continue
                cur.execute(sql_text)
                cur.execute(
                    """
                    INSERT INTO schema_migrations (filename, sha256, applied_at)
                    VALUES (%s, %s, now())
                    ON CONFLICT (filename) DO UPDATE SET sha256 = EXCLUDED.sha256, applied_at = now();
                    """,
                    (sql_path.name, digest),
                )
                print(f"[OK] Applied migration: {sql_path.name}")
                applied_count += 1

    print(f"[OK] ParadeDB migrations up to date ({applied_count} applied, {len(sql_files)} total).")


if __name__ == "__main__":
    main()
