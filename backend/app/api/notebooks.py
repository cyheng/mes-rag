"""Notebook CRUD and document attachment routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_app_settings
from app.core.config import AppSettings
from app.core.db import run_db
from app.core.security import require_admin
from app.repositories import notebook_repository as notebook_repo
from app.schemas.common import OkResponse
from app.schemas.notebooks import (
    NotebookAttachResponse,
    NotebookCreate,
    NotebookCreateResponse,
    NotebookDocAttach,
    NotebookListResponse,
)

router = APIRouter(tags=["notebooks"])


@router.get("/api/notebooks")
async def list_notebooks(settings: AppSettings = Depends(get_app_settings)) -> NotebookListResponse:
    items = await run_db(notebook_repo.list_notebooks, settings.psycopg_dsn)
    return NotebookListResponse.model_validate({"notebooks": items})


@router.post("/api/notebooks")
async def create_notebook(
    req: NotebookCreate,
    settings: AppSettings = Depends(get_app_settings),
) -> NotebookCreateResponse:
    created = await run_db(notebook_repo.create_notebook, settings.psycopg_dsn, req.name, req.description)
    return NotebookCreateResponse.model_validate(created)


@router.post("/api/notebooks/{notebook_id}/documents")
async def attach_docs_to_notebook(
    notebook_id: str,
    req: NotebookDocAttach,
    settings: AppSettings = Depends(get_app_settings),
) -> NotebookAttachResponse:
    await run_db(notebook_repo.attach_documents, settings.psycopg_dsn, notebook_id, req.doc_ids)
    return NotebookAttachResponse(ok=True, attached=len(req.doc_ids))


@router.delete("/api/notebooks/{notebook_id}", dependencies=[Depends(require_admin)])
async def delete_notebook(
    notebook_id: str,
    settings: AppSettings = Depends(get_app_settings),
) -> OkResponse:
    await run_db(notebook_repo.delete_notebook, settings.psycopg_dsn, notebook_id)
    return OkResponse(ok=True)
