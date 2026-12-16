"""Unit tests for fine-grained ingest progress: JobProgressReporter, ParseProgressTracker, VLM & embedding callbacks."""

from __future__ import annotations

import asyncio
import types
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from app.core.config import get_settings
from app.llm_gateway.model_gateway import ModelGateway
from app.ingestion.models import PageInfo
from app.ingestion.pipeline import PROGRESS_SPANS, ParseProgressTracker
from app.ingestion.vlm_pipeline import run_two_stage_vlm
from app.workers.progress import JobProgressReporter


def _recorder(delay: float = 0.0) -> tuple[list[tuple[str, int, dict]], object]:
    calls: list[tuple[str, int, dict]] = []

    async def fake_emit(job_id, status, stage, pct, detail=None, error_message=None, settings=None):
        if delay:
            await asyncio.sleep(delay)
        calls.append((stage, pct, dict(detail or {})))

    return calls, fake_emit


async def test_reporter_maps_fraction_into_range_and_is_monotonic() -> None:
    calls, emit = _recorder()
    rep = JobProgressReporter("j1", 5, 88, base_detail={"file_name": "a.pdf"}, emit=emit)

    await rep("parsing", 0.0)
    await rep("parsing", 0.5, {"progress_text": "第 1-20 / 40 页"})
    await rep("parsing", 0.3)  # must not go backwards
    await rep("embedding", 1.0)

    pcts = [p for _, p, _ in calls]
    assert pcts == sorted(pcts)
    assert pcts[0] == 5 and pcts[-1] == 88
    assert calls[1][2] == {"file_name": "a.pdf", "progress_text": "第 1-20 / 40 页"}


async def test_reporter_dedups_identical_updates() -> None:
    calls, emit = _recorder()
    rep = JobProgressReporter("j1", 0, 100, emit=emit)
    for _ in range(5):
        await rep("parsing", 0.101)
    await rep("parsing", 0.101, {"progress_text": "x"})  # text change -> new event
    assert len(calls) == 2


async def test_reporter_coalesces_concurrent_updates_latest_wins_in_order() -> None:
    calls, emit = _recorder(delay=0.02)
    rep = JobProgressReporter("j1", 0, 100, emit=emit)
    await asyncio.gather(*[rep("embedding", i / 20) for i in range(1, 21)])

    pcts = [p for _, p, _ in calls]
    assert pcts == sorted(pcts)
    assert pcts[-1] == 100  # the newest update is never dropped
    assert len(calls) < 20  # intermediate updates were coalesced while an emit was in flight


async def test_reporter_swallows_emit_errors() -> None:
    async def boom(*args, **kwargs):
        raise RuntimeError("db down")

    rep = JobProgressReporter("j1", 0, 100, emit=boom)
    await rep("parsing", 0.5)  # must not raise
    assert rep.last_pct == 50


def test_parse_tracker_creeps_within_segment_but_never_passes_it() -> None:
    tr = ParseProgressTracker(default_sec_per_page=1.0)
    assert tr.fraction() == 0.0

    tr.update(0, 100, 20)
    _, _, _, seg_t = tr._state  # type: ignore[misc]
    f_early = tr.fraction(seg_t + 1)
    f_late = tr.fraction(seg_t + 10_000)
    assert 0.0 < f_early < f_late < 0.20
    assert tr.progress_text() == "第 1-20 / 100 页"

    tr.update(20, 100, 40)
    _, _, _, seg_t2 = tr._state  # type: ignore[misc]
    assert abs(tr.fraction(seg_t2) - 0.20) < 1e-9
    assert tr.fraction(seg_t2 + 10_000) < 0.40

    tr.update(100, 100, 100)
    assert tr.fraction() == 1.0
    assert tr.progress_text() == "共 100 页"


def test_parse_tracker_unknown_size_uses_time_creep() -> None:
    tr = ParseProgressTracker(unknown_size_sec=10.0)
    tr.update(0, 0, 0)
    _, _, _, seg_t = tr._state  # type: ignore[misc]
    assert 0.0 < tr.fraction(seg_t + 5) < tr.fraction(seg_t + 50) <= ParseProgressTracker.CREEP_CAP
    assert tr.progress_text() == ""


def test_progress_spans_are_contiguous_and_cover_unit_interval() -> None:
    spans = list(PROGRESS_SPANS.values())
    assert spans[0][0] >= 0.0 and spans[-1][1] == 1.0
    for (_, hi), (lo, _) in zip(spans, spans[1:]):
        assert hi == lo


async def test_run_two_stage_vlm_reports_triage_and_extract_progress(tmp_path: Path) -> None:
    pages: dict[int, PageInfo] = {}
    for pno in (1, 2, 3):
        (tmp_path / f"t{pno}.png").write_bytes(b"\x89PNG")
        (tmp_path / f"h{pno}.png").write_bytes(b"\x89PNG")
        pages[pno] = PageInfo(
            page_no=pno, is_vlm_candidate=True, thumb_rel_path=f"t{pno}.png", image_rel_path=f"h{pno}.png"
        )

    async def fake_chat(messages, role, **kwargs):
        if role == "vlm_triage":
            return types.SimpleNamespace(content='{"keep": true, "category": "flowchart", "reason": "流程图"}')
        return types.SimpleNamespace(content="## 节点 A -> B")

    gw = MagicMock()
    gw.chat = fake_chat
    events: list[tuple[str, int, int]] = []

    async def on_progress(phase: str, done: int, total: int) -> None:
        events.append((phase, done, total))

    used = await run_two_stage_vlm(gw, pages, tmp_path, budget_limit=2, on_progress=on_progress)

    assert used == 2
    triage = [e for e in events if e[0] == "triage"]
    extract = [e for e in events if e[0] == "extract"]
    assert triage[0] == ("triage", 0, 3) and triage[-1] == ("triage", 3, 3)
    assert extract[0] == ("extract", 0, 2) and extract[-1] == ("extract", 2, 2)
    assert events.index(triage[-1]) < events.index(extract[0])


async def test_embed_reports_per_batch_progress_and_keeps_order() -> None:
    gw = ModelGateway(get_settings(), log_usage=False)
    batch_size = gw._get_role_cfg("embedding").batch_size
    texts = [f"t{i}" for i in range(batch_size * 2 + 1)]

    async def fake_create(model, input):
        await asyncio.sleep(0)
        data = [types.SimpleNamespace(index=i, embedding=[float(len(s))]) for i, s in enumerate(input)]
        return types.SimpleNamespace(data=data, usage=types.SimpleNamespace(prompt_tokens=len(input)))

    fake_client = MagicMock()
    fake_client.embeddings.create = fake_create
    fake_client.close = AsyncMock()
    gw._openai_clients["embedding"] = fake_client

    seen: list[tuple[int, int]] = []

    async def on_batch_done(done: int, total: int) -> None:
        seen.append((done, total))

    res = await gw.embed(texts, on_batch_done=on_batch_done)
    await gw.close()

    assert len(res.vectors) == len(texts)
    assert [v[0] for v in res.vectors] == [float(len(s)) for s in texts]
    assert len(seen) == 3
    assert seen[-1] == (len(texts), len(texts))
    assert [d for d, _ in seen] == sorted(d for d, _ in seen)


async def test_ingest_file_emits_smooth_parse_progress_while_docling_runs(tmp_path: Path, monkeypatch) -> None:
    """Simulate a slow segmented Docling run: the ticker must keep emitting rising 'parsing' progress."""
    import time as _time

    from app.ingestion import pipeline as pl
    from app.ingestion.models import ParsedDocument

    calls_db: list[str] = []

    async def fake_run_db(fn, *args, **kwargs):
        calls_db.append(getattr(fn, "__name__", "?"))
        if getattr(fn, "__name__", "") == "prepare_document_row":
            return ("doc-1", False, "", None)
        return None

    monkeypatch.setattr(pl, "run_db", fake_run_db)

    class SlowParser:
        def parse(self, file_path, extract_visual_profile=True, progress_cb=None):
            for start in (0, 20):
                progress_cb(start, 40, start + 20)
                _time.sleep(1.8)  # long enough for at least one 1.5s ticker beat per segment
            progress_cb(40, 40, 40)
            return ParsedDocument(file_name="x.pdf", file_ext=".pdf", page_count=40, elements=[], pages={})

    f = tmp_path / "x.pdf"
    f.write_bytes(b"%PDF-1.4 fake")
    pipe = pl.IngestionPipeline(settings=get_settings(), gateway=MagicMock(), parser=SlowParser())  # type: ignore[arg-type]

    events: list[tuple[str, float, dict]] = []

    async def on_progress(stage: str, frac: float, detail: dict) -> None:
        events.append((stage, frac, detail))

    res = await pipe.ingest_file(f, vlm_enabled=False, render_all_candidates=False, on_progress=on_progress)

    assert res.status == "failed"  # zero chunks from the fake parser -> graceful failure path
    parsing = [e for e in events if e[0] == "parsing"]
    texts = {e[2].get("progress_text") for e in parsing}
    assert "第 1-20 / 40 页" in texts and "第 21-40 / 40 页" in texts
    fracs = [e[1] for e in parsing]
    assert fracs == sorted(fracs)
    lo, hi = PROGRESS_SPANS["parsing"]
    assert fracs[0] == lo and fracs[-1] == hi
    assert any(lo < x < hi for x in fracs)  # intermediate ticks between start and end
    assert [e[0] for e in events][-2:] == ["rendering", "chunking"]
