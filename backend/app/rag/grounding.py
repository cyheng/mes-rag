"""Deterministic RAG grounding verification:
- <evidence_check> parsing, streaming splitter, verbatim quote verification,
  deterministic entity alignment cross-checks, and inline citation auditing.
- Re-exports gap detection helpers from `app.rag.gap_detection` for backward compatibility.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from app.rag.evidence_stream import (
    EVIDENCE_CLOSE_TAG,
    EVIDENCE_OPEN_TAG,
    MAX_EVIDENCE_BLOCK_CHARS,
    EvidenceStreamSplitter,
    parse_evidence_response,
)
from app.rag.gap_detection import (
    ScopeDocMeta,
    SoftAlert,
    _alpha_prefix,
    _compact_ocr_haystack,
    detect_soft_alerts,
    extract_phases_and_versions,
    extract_strong_codes,
    extract_system_modules,
    format_soft_alerts_prompt,
    normalize_code_ocr,
)
from app.rag.models import RetrievedChunk

# Inline citation matcher mirroring frontend/src/utils/citations.ts
_RE_INLINE_CITE = re.compile(
    r"`?\[([^\[\]\n]{2,160}?)\s+"
    r"((?:(?:P\.?\s*|Slide\s*)(?:\d+(?:\s*-\s*(?:P\.?\s*|Slide\s*)?\d+)?|\?)(?:\s+[^\[\]\n]{1,36})?)"
    r"|(?:§[^\[\]\n]{1,60}))\]`?",
    re.IGNORECASE,
)


def _normalize_for_quote_match(text: str) -> str:
    """Normalize text for verbatim quote lookup across PDF line breaks, Markdown pipes, and width variants."""
    s = unicodedata.normalize("NFKC", text or "").lower()
    # Keep CJK characters, ASCII alphanumerics, decimal points, percent, and +/- signs
    return re.sub(r"[^\u4e00-\u9fff0-9a-z.%+-]+", "", s)


def verify_quote_in_chunk(quote: str, chunk_content: str) -> tuple[bool, str]:
    """Deterministically check whether an extracted quote appears verbatim in the cited chunk."""
    q_raw = (quote or "").strip()
    if not q_raw or not chunk_content:
        return False, "missing"

    if q_raw in chunk_content:
        return True, "exact"

    q_norm = _normalize_for_quote_match(q_raw)
    if len(q_norm) < 4:
        return False, "too_short"

    c_norm = _normalize_for_quote_match(chunk_content)
    if q_norm in c_norm:
        return True, "normalized"

    # Support quotes abbreviated with "..." or "……" if every segment appears in order
    parts = [p.strip() for p in re.split(r"\.{3,}|…+", q_raw) if p.strip()]
    if len(parts) >= 2:
        pos = 0
        matched_segments = 0
        for part in parts:
            pn = _normalize_for_quote_match(part)
            if len(pn) < 4:
                continue
            idx = c_norm.find(pn, pos)
            if idx < 0:
                return False, "missing"
            pos = idx + len(pn)
            matched_segments += 1
        if matched_segments >= 2:
            return True, "segment"

    return False, "missing"


def check_entity_alignment(
    question_entity: str,
    source_entity: str,
    chunk_content: str,
    chunk_doc_name: str,
    model_entity_match: bool | None,
) -> tuple[bool, list[str]]:
    """Deterministically cross-check question_entity vs source_entity to expose entity slippage."""
    reasons: list[str] = []

    if model_entity_match is False:
        reasons.append("模型核对标记实体或条件不一致")

    q_codes = extract_strong_codes(question_entity)
    s_codes = extract_strong_codes(source_entity)
    if q_codes:
        s_norms = {normalize_code_ocr(c) for c in s_codes}
        s_compact = _compact_ocr_haystack(source_entity)
        chunk_hay = _compact_ocr_haystack(f"{chunk_doc_name}\n{chunk_content}")
        conflicting_q: list[str] = []
        conflicting_s: list[str] = []
        absent_in_chunk: list[str] = []

        for qc in q_codes:
            qn = normalize_code_ocr(qc)
            if not qn:
                continue
            if qn in s_norms or qn in s_compact:
                continue
            q_pref = _alpha_prefix(qc)
            # Same-prefix different code in source_entity (e.g. EXC_008 vs EXC_005, PBA430-BB99 vs PBA430-BB30, S7-1500 vs S7-319)
            same_pref_conflicts = [
                sc for sc in s_codes if q_pref and _alpha_prefix(sc) == q_pref and normalize_code_ocr(sc) != qn
            ]
            if same_pref_conflicts:
                conflicting_q.append(qc)
                for sc in same_pref_conflicts:
                    if sc not in conflicting_s:
                        conflicting_s.append(sc)
                continue
            # If the asked code is not even in the cited chunk, flag as mismatch / missing in chunk
            if qn not in chunk_hay:
                if s_codes:
                    conflicting_q.append(qc)
                    for sc in s_codes:
                        if sc not in conflicting_s:
                            conflicting_s.append(sc)
                else:
                    absent_in_chunk.append(qc)
            # Otherwise: asked code IS present in the same cited chunk and source_entity only names
            # a different-prefix companion component (e.g. ICS669d meter paired with PBA430-BB30 platform) -> allow.

        if conflicting_q:
            reasons.append(f"编码/型号不一致：{'、'.join(conflicting_q)} ≠ {'、'.join(conflicting_s)}")
        if absent_in_chunk:
            reasons.append(f"所引原文未见编码/型号：{'、'.join(absent_in_chunk)}")
    elif s_codes:
        # Check if source_entity fabricated a code not in the chunk
        hay = _compact_ocr_haystack(f"{chunk_doc_name}\n{chunk_content}")
        ghost = [c for c in s_codes if normalize_code_ocr(c) not in hay]
        if ghost:
            reasons.append(f"所报原文编码未出现在对应切片中：{'、'.join(ghost)}")

    q_phases = extract_phases_and_versions(question_entity)
    s_phases = extract_phases_and_versions(source_entity)
    if q_phases and s_phases:
        if not set(q_phases).intersection(s_phases):
            reasons.append(f"期数/版本不一致：{'、'.join(q_phases)} ≠ {'、'.join(s_phases)}")

    q_mods = extract_system_modules(question_entity)
    s_mods = extract_system_modules(source_entity)
    if q_mods and s_mods and not set(q_mods).intersection(s_mods):
        reasons.append(f"系统模块不一致：{'、'.join(q_mods)} ≠ {'、'.join(s_mods)}")

    return len(reasons) == 0, reasons


def _norm_doc_name(name: str) -> str:
    return re.sub(r"\s+", "", (name or "").lower())


def _parse_page_range(locator: str) -> tuple[int, int] | None:
    if not locator or locator.strip().startswith("§"):
        return None
    m = re.search(r"(\d+)(?:\s*-\s*(?:P\.?\s*|Slide\s*)?(\d+))?", locator, re.IGNORECASE)
    if not m:
        return None
    start = int(m.group(1))
    end = int(m.group(2)) if m.group(2) else start
    return start, end


def _normalize_inline_locator(loc_raw: str) -> str:
    trimmed = (loc_raw or "").strip()
    if trimmed.startswith("§"):
        return re.sub(r"\s+", " ", trimmed)
    m = re.match(r"^((?:P\.?\s*|Slide\s*)(?:\d+(?:\s*-\s*(?:P\.?\s*|Slide\s*)?\d+)?|\?))", trimmed, re.IGNORECASE)
    core = m.group(1) if m else trimmed
    core = re.sub(r"P\.\s*", "P", core, flags=re.IGNORECASE)
    core = re.sub(r"P\s+(\d)", r"P\1", core, flags=re.IGNORECASE)
    core = re.sub(r"\s*-\s*", "-", core)
    return re.sub(r"\s+", " ", core).strip()


def _inline_cite_matches_any(doc_hint: str, locator_raw: str, selected: Sequence[RetrievedChunk]) -> bool:
    if not selected:
        return False
    norm_doc = _norm_doc_name(doc_hint)
    norm_loc = re.sub(r"\s+", "", _normalize_inline_locator(locator_raw)).lower()
    target_range = _parse_page_range(norm_loc)

    for c in selected:
        c_doc = _norm_doc_name(c.doc_name)
        doc_match = bool(norm_doc) and (norm_doc in c_doc or c_doc in norm_doc)
        c_loc = re.sub(r"\s+", "", (c.locator_label or "")).lower()

        if doc_match and c_loc == norm_loc:
            return True
        if doc_match and norm_loc.startswith("§"):
            sec_body = norm_loc[1:]
            if sec_body and (
                sec_body in c_loc
                or (c_loc.startswith("§") and c_loc[1:] in sec_body)
                or sec_body in _norm_doc_name(c.section_path)
            ):
                return True
        if doc_match and target_range is not None:
            c_range = _parse_page_range(c.locator_label)
            if c_range and c_range[0] <= target_range[0] <= c_range[1]:
                return True
            if c.page_numbers and any(target_range[0] <= p <= target_range[1] for p in c.page_numbers):
                return True
    return False


def audit_inline_citations(answer_text: str, selected: Sequence[RetrievedChunk]) -> tuple[int, int, list[str]]:
    """Verify every inline [DocName Pxx/Slide x/§sec] citation in Markdown against retrieved chunks."""
    if not answer_text:
        return 0, 0, []
    total = 0
    matched = 0
    unmatched: list[str] = []
    seen_unmatched: set[str] = set()
    for m in _RE_INLINE_CITE.finditer(answer_text):
        total += 1
        doc_hint = m.group(1).strip()
        loc_raw = m.group(2).strip()
        if _inline_cite_matches_any(doc_hint, loc_raw, selected):
            matched += 1
        else:
            label = f"[{doc_hint} {loc_raw}]"
            if label not in seen_unmatched:
                seen_unmatched.add(label)
                unmatched.append(label)
    return total, matched, unmatched


@dataclass
class VerifiedEvidenceItem:
    question_entity: str
    source_entity: str
    ref_no: int | None
    chunk_id: int | None
    doc_name: str
    locator_label: str
    quote: str
    model_entity_match: bool | None
    quote_verified: bool
    quote_match_mode: str
    entity_aligned: bool
    mismatch_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_entity": self.question_entity,
            "source_entity": self.source_entity,
            "ref_no": self.ref_no,
            "chunk_id": self.chunk_id,
            "doc_name": self.doc_name,
            "locator_label": self.locator_label,
            "quote": self.quote,
            "model_entity_match": self.model_entity_match,
            "quote_verified": self.quote_verified,
            "quote_match_mode": self.quote_match_mode,
            "entity_aligned": self.entity_aligned,
            "mismatch_reasons": list(self.mismatch_reasons),
        }


@dataclass
class GroundingReport:
    has_evidence_block: bool
    parse_error: str | None
    model_verdict: str | None
    items: list[VerifiedEvidenceItem]
    verified_quotes: int
    unverified_quotes: int
    entity_mismatches: int
    inline_citations_total: int
    inline_citations_matched: int
    unmatched_inline_citations: list[str]
    has_risk: bool
    summary_warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_evidence_block": self.has_evidence_block,
            "parse_error": self.parse_error,
            "model_verdict": self.model_verdict,
            "items": [it.to_dict() for it in self.items],
            "verified_quotes": self.verified_quotes,
            "unverified_quotes": self.unverified_quotes,
            "entity_mismatches": self.entity_mismatches,
            "inline_citations_total": self.inline_citations_total,
            "inline_citations_matched": self.inline_citations_matched,
            "unmatched_inline_citations": list(self.unmatched_inline_citations),
            "has_risk": self.has_risk,
            "summary_warnings": list(self.summary_warnings),
        }


def verify_grounding(
    evidence_obj: dict[str, Any] | None,
    parse_error: str | None,
    answer_text: str,
    selected: Sequence[RetrievedChunk],
) -> GroundingReport:
    """Run deterministic Quote-First & inline-citation verification against retrieved chunks."""
    verdict_raw = str(evidence_obj.get("verdict", "")).strip().lower() if isinstance(evidence_obj, dict) else ""
    model_verdict = verdict_raw if verdict_raw in ("answerable", "partial", "unanswerable") else None

    verified_items: list[VerifiedEvidenceItem] = []
    verified_quotes = 0
    unverified_quotes = 0
    entity_mismatches = 0

    raw_items = evidence_obj.get("items", []) if isinstance(evidence_obj, dict) else []
    if isinstance(raw_items, list):
        for raw in raw_items[:6]:
            if not isinstance(raw, dict):
                continue
            q_ent = str(raw.get("question_entity", "")).strip()[:120]
            s_ent = str(raw.get("source_entity", "")).strip()[:120]
            quote = str(raw.get("quote", "")).strip()[:300]
            m_match_raw = raw.get("entity_match")
            m_match = m_match_raw if isinstance(m_match_raw, bool) else None

            ref_no: int | None = None
            raw_ref = raw.get("ref_no")
            if isinstance(raw_ref, int):
                ref_no = raw_ref
            elif isinstance(raw_ref, str) and raw_ref.strip().isdigit():
                ref_no = int(raw_ref.strip())

            chunk = selected[ref_no - 1] if (ref_no is not None and 1 <= ref_no <= len(selected)) else None
            if chunk is None:
                quote_ok, match_mode = False, "invalid_ref"
                reasons = [f"引用编号 ref_no={ref_no} 超出检索切片范围（1..{len(selected)}）"]
                if m_match is False:
                    reasons.append("模型核对标记实体或条件不一致")
                aligned = False
                unverified_quotes += 1
                entity_mismatches += 1
                verified_items.append(
                    VerifiedEvidenceItem(
                        question_entity=q_ent,
                        source_entity=s_ent,
                        ref_no=ref_no,
                        chunk_id=None,
                        doc_name="",
                        locator_label="",
                        quote=quote,
                        model_entity_match=m_match,
                        quote_verified=quote_ok,
                        quote_match_mode=match_mode,
                        entity_aligned=aligned,
                        mismatch_reasons=reasons,
                    )
                )
                continue

            quote_ok, match_mode = verify_quote_in_chunk(quote, chunk.content)
            aligned, reasons = check_entity_alignment(q_ent, s_ent, chunk.content, chunk.doc_name, m_match)
            if not quote_ok:
                reasons.append("摘录原话未在对应引用切片中逐字命中")
                unverified_quotes += 1
            else:
                verified_quotes += 1
            if not aligned:
                entity_mismatches += 1

            verified_items.append(
                VerifiedEvidenceItem(
                    question_entity=q_ent,
                    source_entity=s_ent,
                    ref_no=ref_no,
                    chunk_id=chunk.chunk_id,
                    doc_name=chunk.doc_name,
                    locator_label=chunk.locator_label,
                    quote=quote,
                    model_entity_match=m_match,
                    quote_verified=quote_ok,
                    quote_match_mode=match_mode,
                    entity_aligned=aligned,
                    mismatch_reasons=reasons,
                )
            )

    inline_total, inline_matched, unmatched_inline = audit_inline_citations(answer_text, selected)

    warnings: list[str] = []
    if entity_mismatches > 0:
        warnings.append(f"检测到 {entity_mismatches} 条证据存在实体/型号/阶段不一致，请重点核对原文摘录。")
    if unverified_quotes > 0:
        warnings.append(f"有 {unverified_quotes} 条摘录原话未在所引切片中逐字命中，请点击角标人工复核。")
    if unmatched_inline:
        warnings.append(f"正文中存在未匹配本次检索切片的角标：{'、'.join(unmatched_inline[:3])}。")

    has_risk = bool(entity_mismatches > 0 or unverified_quotes > 0 or unmatched_inline)
    return GroundingReport(
        has_evidence_block=evidence_obj is not None,
        parse_error=parse_error,
        model_verdict=model_verdict,
        items=verified_items,
        verified_quotes=verified_quotes,
        unverified_quotes=unverified_quotes,
        entity_mismatches=entity_mismatches,
        inline_citations_total=inline_total,
        inline_citations_matched=inline_matched,
        unmatched_inline_citations=unmatched_inline,
        has_risk=has_risk,
        summary_warnings=warnings,
    )
