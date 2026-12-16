"""Repository for notebooks and notebook-document links."""

from __future__ import annotations

from typing import Any

from app.core.db import db_connection


def list_notebooks(dsn: str) -> list[dict[str, Any]]:
    with db_connection(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT n.id::text, n.name, n.description,
                       (SELECT count(*) FROM notebook_documents nd WHERE nd.notebook_id = n.id) AS doc_count,
                       n.created_at
                FROM notebooks n
                ORDER BY n.created_at DESC;
                """
            )
            return [
                {
                    "id": r[0],
                    "name": r[1],
                    "description": r[2],
                    "doc_count": r[3],
                    "created_at": r[4].isoformat(),
                }
                for r in cur.fetchall()
            ]


def create_notebook(dsn: str, name: str, description: str) -> dict[str, Any]:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO notebooks (name, description) VALUES (%s, %s) RETURNING id::text, created_at;",
                (name, description),
            )
            nid, ts = cur.fetchone()
    return {"id": nid, "name": name, "description": description, "created_at": ts.isoformat()}


def attach_documents(dsn: str, notebook_id: str, doc_ids: list[str]) -> None:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            for did in doc_ids:
                cur.execute(
                    """
                    INSERT INTO notebook_documents (notebook_id, doc_id)
                    VALUES (%s, %s) ON CONFLICT DO NOTHING;
                    """,
                    (notebook_id, did),
                )


def delete_notebook(dsn: str, notebook_id: str) -> None:
    with db_connection(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM notebooks WHERE id = %s;", (notebook_id,))
