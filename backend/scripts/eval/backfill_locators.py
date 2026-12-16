"""Automatically backfill exact locator labels & chunk IDs into the Golden Dataset using anchor_quote."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.core.config import PROJECT_ROOT, get_settings

GOLDEN_PATH = PROJECT_ROOT / "data" / "eval" / "golden_stage1a_private.json"


def _extract_probe_terms(anchor: str) -> list[str]:
    # Split on separators and pick longest distinctive phrases
    parts = [p.strip() for p in re.split(r"[|；;，,、\s]+", anchor) if len(p.strip()) >= 3]
    parts.sort(key=len, reverse=True)
    return parts[:6]


def main() -> None:
    settings = get_settings()
    data = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))

    matched_sources = 0
    total_sources = 0

    with psycopg.connect(settings.psycopg_dsn) as conn:
        with conn.cursor() as cur:
            for item in data["items"]:
                for src in item.get("sources", []):
                    total_sources += 1
                    doc_name = src["doc_name"]
                    anchor = src.get("anchor_quote", "")
                    terms = _extract_probe_terms(anchor)

                    cur.execute(
                        """
                        SELECT c.id, c.locator_label, c.content
                        FROM chunks c
                        JOIN documents d ON d.id = c.doc_id
                        WHERE d.file_name = %s AND d.status = 'ready';
                        """,
                        (doc_name,),
                    )
                    rows = cur.fetchall()
                    if not rows:
                        print(f"[WARN] {item['id']} doc not indexed: {doc_name}")
                        continue

                    scored: list[tuple[int, int, str]] = []
                    for cid, loc, content in rows:
                        hits = sum(1 for t in terms if t.lower() in content.lower())
                        if hits > 0:
                            scored.append((hits, cid, loc))
                    scored.sort(key=lambda x: x[0], reverse=True)

                    if scored:
                        best_hits = scored[0][0]
                        top_matches = [x for x in scored if x[0] >= max(1, best_hits - 1)][:4]
                        src["matched_chunk_ids"] = [x[1] for x in top_matches]
                        src["locator"] = top_matches[0][2]
                        src["matched_locators"] = list(dict.fromkeys(x[2] for x in top_matches))
                        matched_sources += 1
                        print(f"[OK]   {item['id']} -> {doc_name[:18]}... | loc={src['matched_locators']} (hits={best_hits}/{len(terms)})")
                    else:
                        print(f"[MISS] {item['id']} -> {doc_name[:18]}... | terms={terms[:3]}")

    GOLDEN_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nBackfill complete: {matched_sources}/{total_sources} sources matched -> {GOLDEN_PATH}")


if __name__ == "__main__":
    main()
