"""Repository for Studio notes persisted in `notes`."""

from __future__ import annotations

import json
from typing import Any

from app.core.db import db_connection


def list_notes(
    dsn: str,
    notebook_id: str | None = None,
    note_type: str | None = None,
) -> list[dict[str, Any]]:
    where = ["1=1"]
    params: list[Any] = []
    if notebook_id:
        where.append("notebook_id = %s")
        params.append(notebook_id)
    if note_type:
        where.append("note_type = %s")
        params.append(note_type)

    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT id::text, title, note_type, content_md, structured_json, mermaid_code, source_doc_ids, created_at
                FROM notes WHERE {' AND '.join(where)}
                ORDER BY created_at DESC LIMIT 100;
                """,
                params,
            )
            return [
                {
                    "id": r[0],
                    "title": r[1],
                    "note_type": r[2],
                    "content_md": r[3],
                    "structured_json": r[4],
                    "mermaid_code": r[5],
                    "source_doc_ids": [str(x) for x in (r[6] or [])],
                    "created_at": r[7].isoformat(),
                }
                for r in cur.fetchall()
            ]


def create_note(
    dsn: str,
    *,
    notebook_id: str | None,
    title: str,
    note_type: str,
    content_md: str,
    structured_json: dict[str, Any] | None,
    mermaid_code: str | None,
    source_doc_ids: list[str],
) -> tuple[str, Any]:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO notes (notebook_id, title, note_type, content_md, structured_json, mermaid_code, source_doc_ids)
                VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s::uuid[])
                RETURNING id::text, created_at;
                """,
                (
                    notebook_id,
                    title,
                    note_type,
                    content_md,
                    json.dumps(structured_json, ensure_ascii=False) if structured_json is not None else None,
                    mermaid_code,
                    source_doc_ids,
                ),
            )
            return cur.fetchone()


def delete_note(dsn: str, note_id: str) -> None:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM notes WHERE id = %s;", (note_id,))
