"""Resumable background pre-warmer that converts existing PPTX/DOCX docs into cached preview.pdf files."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.core.config import get_settings
from app.ingestion.renderer import PageRenderer


def main() -> None:
    settings = get_settings()
    renderer = PageRenderer(settings.parser.libreoffice_bin)

    with psycopg.connect(settings.psycopg_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id::text, file_name, file_ext, source_abs_path, rel_path
                FROM documents
                WHERE status = 'ready' AND lower(file_ext) IN ('.pptx', '.docx', '.ppt', '.doc')
                ORDER BY file_size_bytes ASC;
                """
            )
            rows = cur.fetchall()

    total = len(rows)
    already_cached = 0
    converted = 0
    failed = 0
    t_all = time.perf_counter()
    print(f"[START] Prewarming Office preview.pdf for {total} ready PPTX/DOCX docs...", flush=True)

    for idx, (doc_id, fname, ext, abs_path, rel_path) in enumerate(rows, 1):
        dest_pdf = settings.storage_root / "docs" / doc_id / "preview.pdf"
        if dest_pdf.is_file() and dest_pdf.stat().st_size > 0:
            already_cached += 1
            continue

        src = Path(abs_path) if abs_path and Path(abs_path).is_file() else None
        if src is None:
            search_roots = [settings.storage_root / "uploads"]
            if env_corpus := os.getenv("CORPUS_DIR"):
                search_roots.append(Path(env_corpus))
            for base in search_roots:
                cand = base / rel_path
                if cand.is_file():
                    src = cand
                    break
        if src is None:
            print(f"[{idx}/{total}] [SKIP] Missing source file: {fname}", flush=True)
            failed += 1
            continue

        t0 = time.perf_counter()
        try:
            renderer.convert_office_to_pdf(src, dest_pdf)
            dt = time.perf_counter() - t0
            mb = dest_pdf.stat().st_size / (1024 * 1024)
            converted += 1
            print(f"[{idx}/{total}] [OK] {fname} ({dt:.1f}s, {mb:.1f} MB)", flush=True)
        except Exception as exc:
            failed += 1
            print(f"[{idx}/{total}] [FAIL] {fname}: {exc}", flush=True)

    elapsed = time.perf_counter() - t_all
    print(
        f"[DONE] total={total} | already_cached={already_cached} | newly_converted={converted} | failed={failed} | elapsed={elapsed:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
