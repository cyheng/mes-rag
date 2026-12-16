"""Refresh chunks.code_tokens in ParadeDB using the latest industrial code regex."""

from __future__ import annotations

import sys
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.core.config import get_settings
from app.ingestion.postprocess import extract_code_tokens


def main() -> None:
    settings = get_settings()
    updated = 0
    with psycopg.connect(settings.psycopg_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, content FROM chunks;")
            rows = cur.fetchall()
            for cid, content in rows:
                toks = extract_code_tokens(content)
                cur.execute("UPDATE chunks SET code_tokens = %s WHERE id = %s;", (toks, cid))
                updated += 1
        conn.commit()
    print(f"[OK] Refreshed code_tokens for {updated} chunks.")


if __name__ == "__main__":
    main()
