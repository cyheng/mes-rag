"""Full 1.2GB corpus ingestion benchmark with per-stage profiling, peak RSS/VRAM tracking, and QuotaExceeded circuit breaker."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.core.config import PROJECT_ROOT, get_settings
from app.llm_gateway.model_gateway import ModelGateway, QuotaExceededError
from app.ingestion.pipeline import IngestionPipeline

SUPPORTED_EXTS = {".pdf", ".pptx", ".docx", ".md"}
PROFILE_OUT = PROJECT_ROOT / "data" / "eval" / "full_ingest_profile.json"


def _db_storage_snapshot(dsn: str) -> dict[str, Any]:
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    pg_size_pretty(pg_database_size(current_database())) AS db_size,
                    pg_size_pretty(pg_relation_size('chunks')) AS chunks_table_size,
                    pg_size_pretty(pg_relation_size('idx_chunks_embedding_hnsw')) AS hnsw_index_size,
                    pg_size_pretty(pg_relation_size('idx_chunks_bm25')) AS bm25_index_size,
                    (SELECT count(*) FROM documents WHERE status = 'ready') AS docs_ready,
                    (SELECT count(*) FROM documents WHERE status = 'needs_vlm') AS docs_needs_vlm,
                    (SELECT count(*) FROM documents WHERE status = 'failed') AS docs_failed,
                    (SELECT count(*) FROM chunks) AS total_chunks;
                """
            )
            r = cur.fetchone()
            return {
                "db_size": r[0],
                "chunks_table_size": r[1],
                "hnsw_index_size": r[2],
                "bm25_index_size": r[3],
                "docs_ready": r[4],
                "docs_needs_vlm": r[5],
                "docs_failed": r[6],
                "total_chunks": r[7],
            }


async def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark full corpus ingestion with profiling")
    ap.add_argument("corpus_dir", help="Root corpus directory")
    ap.add_argument("--vlm", action="store_true", help="Enable VLM during full ingest (off by default to protect quota)")
    ap.add_argument("--vlm-budget", type=int, default=4, help="VLM budget per doc if --vlm enabled")
    ap.add_argument("--batch-db", action="store_true", help="Use psycopg3 executemany pipelined DB inserts")
    ap.add_argument("--force", action="store_true", help="Re-ingest already ready documents")
    args = ap.parse_args()

    root = Path(args.corpus_dir)
    files: list[tuple[Path, str, str]] = []
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS and not f.name.startswith("~$"):
            rel = f.relative_to(root)
            cat = rel.parts[0] if len(rel.parts) > 1 else root.name
            files.append((f, cat, str(rel)))

    settings = get_settings()
    gateway = ModelGateway(settings)
    pipeline = IngestionPipeline(settings=settings, gateway=gateway, use_batch_db_insert=args.batch_db)

    records: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    quota_halted = False
    peak_rss = 0.0
    peak_vram = 0.0

    print(f"=== Full Corpus Benchmark: {len(files)} files | vlm={args.vlm} | batch_db={args.batch_db} ===")
    try:
        for idx, (fp, cat, rel) in enumerate(files, start=1):
            size_mb = round(fp.stat().st_size / (1024 * 1024), 2)
            print(f"[{idx:02d}/{len(files)}] {fp.name} ({size_mb} MB, cat={cat}) ...", flush=True)
            try:
                res = await pipeline.ingest_file(
                    file_path=fp,
                    category=cat,
                    rel_path=rel,
                    vlm_enabled=args.vlm,
                    vlm_budget_limit=args.vlm_budget,
                    render_all_candidates=args.vlm,
                    force=args.force,
                )
            except QuotaExceededError as qerr:
                print(f"\n[QUOTA HALT] API quota exhausted: {qerr}")
                quota_halted = True
                break

            rss = float(res.timings.get("rss_mb", 0.0))
            vram = float(res.timings.get("vram_mb", 0.0))
            peak_rss = max(peak_rss, rss)
            peak_vram = max(peak_vram, vram)

            rec = {
                "file_name": fp.name,
                "rel_path": rel,
                "category": cat,
                "ext": fp.suffix.lower(),
                "size_mb": size_mb,
                "status": res.status,
                "chunks": res.chunk_count,
                "pages": res.page_count,
                "elapsed_sec": res.elapsed_sec,
                "timings": res.timings,
                "error": res.error,
            }
            records.append(rec)
            t_str = (
                f"parse={res.timings.get('parse_sec',0)}s chunk={res.timings.get('chunk_sec',0)}s "
                f"embed={res.timings.get('embed_sec',0)}s db={res.timings.get('db_sec',0)}s "
                f"RSS={rss}MB VRAM={vram}MB"
            )
            print(f"    -> [{res.status.upper()}] chunks={res.chunk_count} total={res.elapsed_sec}s | {t_str}", flush=True)
            if res.error:
                print(f"       ERR: {res.error[:140]}", flush=True)
    finally:
        await gateway.close()

    total_sec = round(time.perf_counter() - t_all, 2)
    db_snap = _db_storage_snapshot(settings.psycopg_dsn)
    summary = {
        "total_files_scanned": len(files),
        "processed_files": len(records),
        "quota_halted": quota_halted,
        "batch_db": args.batch_db,
        "total_elapsed_sec": total_sec,
        "peak_rss_mb": peak_rss,
        "peak_vram_mb": peak_vram,
        "db_snapshot": db_snap,
        "records": records,
    }
    PROFILE_OUT.parent.mkdir(parents=True, exist_ok=True)
    PROFILE_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== Benchmark Finished ===")
    print(f"Total time: {total_sec}s | Peak RSS: {peak_rss} MB | Peak VRAM: {peak_vram} MB | Quota halted: {quota_halted}")
    print("DB Snapshot:", json.dumps(db_snap, ensure_ascii=False))
    print(f"Profile saved to: {PROFILE_OUT}")


if __name__ == "__main__":
    asyncio.run(main())
