"""CLI to ingest one or more local documents into ParadeDB (Stage 1A synchronous runner)."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.config import get_settings
from app.llm_gateway.model_gateway import ModelGateway
from app.ingestion.pipeline import IngestionPipeline

SUPPORTED_EXTS = {".pdf", ".pptx", ".docx", ".md"}


async def run_ingest(args: argparse.Namespace) -> None:
    settings = get_settings()
    gateway = ModelGateway(settings)
    pipeline = IngestionPipeline(settings=settings, gateway=gateway)

    files: list[tuple[Path, str]] = []
    for target in args.paths:
        p = Path(target)
        if not p.exists():
            print(f"[SKIP] Path not found: {p}")
            continue
        if p.is_file():
            files.append((p, args.category or p.parent.name))
        else:
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS and not f.name.startswith("~$"):
                    rel = f.relative_to(p)
                    cat = args.category or (rel.parts[0] if len(rel.parts) > 1 else p.name)
                    files.append((f, cat))

    print(f"Found {len(files)} file(s) to ingest | vlm={not args.no_vlm} | budget={args.vlm_budget} | force={args.force}")
    try:
        for idx, (fp, cat) in enumerate(files, start=1):
            print(f"\n[{idx}/{len(files)}] Ingesting: {fp.name} (category={cat})")
            res = await pipeline.ingest_file(
                file_path=fp,
                category=cat,
                vlm_enabled=not args.no_vlm,
                vlm_budget_limit=args.vlm_budget,
                force=args.force,
            )
            if res.status == "ready":
                print(f"  [READY] doc_id={res.doc_id} | chunks={res.chunk_count} | vlm_pages={res.vlm_pages_used} | {res.elapsed_sec:.1f}s")
            elif res.status == "skipped":
                print(f"  [SKIP]  Already indexed (doc_id={res.doc_id})")
            else:
                print(f"  [FAIL]  {res.error}")
    finally:
        await gateway.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest documents into MES-RAG ParadeDB")
    ap.add_argument("paths", nargs="+", help="File or directory paths to ingest")
    ap.add_argument("--category", default=None, help="Override category label")
    ap.add_argument("--no-vlm", action="store_true", help="Disable VLM visual parsing")
    ap.add_argument("--vlm-budget", type=int, default=8, help="Max HD VLM pages per document")
    ap.add_argument("--force", action="store_true", help="Re-ingest even if SHA-256 already exists")
    args = ap.parse_args()
    asyncio.run(run_ingest(args))


if __name__ == "__main__":
    main()
