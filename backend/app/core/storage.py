"""Local storage layout management, parsed intermediate caching, safe deletion, and orphan GC (FR-A9)."""

from __future__ import annotations

import shutil
from pathlib import Path

from app.core.config import AppSettings, get_settings


class StorageManager:
    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()
        self.root = self.settings.storage_root.resolve()
        (self.root / "docs").mkdir(parents=True, exist_ok=True)
        (self.root / "uploads").mkdir(parents=True, exist_ok=True)

    def doc_dir(self, doc_id: str) -> Path:
        p = self.root / "docs" / doc_id
        p.mkdir(parents=True, exist_ok=True)
        return p

    def doc_pages_dir(self, doc_id: str) -> Path:
        p = self.doc_dir(doc_id) / "pages"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def doc_cache_path(self, doc_id: str) -> Path:
        return self.doc_dir(doc_id) / "parsed_cache.json"

    def delete_doc_assets(self, doc_id: str) -> bool:
        docs_root = (self.root / "docs").resolve()
        target = (docs_root / doc_id).resolve()
        if not target.is_relative_to(docs_root) or target == docs_root:
            return False
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
            return True
        return False

    def gc_orphan_doc_dirs(self, valid_doc_ids: set[str]) -> int:
        """Delete any storage/docs/{doc_id} folders whose doc_id is not in `valid_doc_ids`."""
        docs_root = self.root / "docs"
        if not docs_root.exists():
            return 0

        removed = 0
        for child in docs_root.iterdir():
            if child.is_dir() and child.name not in valid_doc_ids:
                shutil.rmtree(child, ignore_errors=True)
                removed += 1
        return removed
