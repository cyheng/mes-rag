"""Deterministic RAG grounding helpers:
- F (Soft Hints): document-scope & entity gap detection (phase/version, doc type, system module, strong codes).
- E (Quote-First Verification): <evidence_check> parsing, streaming splitter, verbatim quote verification,
  deterministic entity alignment cross-checks, and inline citation auditing.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from app.rag.models import RetrievedChunk

EVIDENCE_OPEN_TAG = "<evidence_check>"
EVIDENCE_CLOSE_TAG = "</evidence_check>"
MAX_EVIDENCE_BLOCK_CHARS = 3200

# ============================================================
# 1. Shared Deterministic Extractors & Normalizers
# ============================================================

_CN_PHASE_MAP = {
    "1": "一期",
    "一": "一期",
    "2": "二期",
    "二": "二期",
    "3": "三期",
    "三": "三期",
    "4": "四期",
    "四": "四期",
    "5": "五期",
    "五": "五期",
}
_RE_PHASE = re.compile(r"(?<![0-9一二三四五六七八九十])第?\s*([一二三四五1-5])\s*期")
_RE_VERSION = re.compile(r"(?<![A-Za-z0-9.])(v\d+(?:\.\d+){1,2})(?![A-Za-z0-9.])", re.IGNORECASE)

# Strong alphanumeric-with-digit industrial codes (uses ASCII boundaries so CJK-adjacent codes like "报EXC_008故障" match)
_RE_STRONG_CODE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9.])\d{1,3}(?:\.\d{1,3}){3}(?![A-Za-z0-9.])"                                         # IPv4: 192.168.0.1
    r"|(?<![A-Za-z0-9.])\d{2,}(?:\.\d{2,}){2,}(?![A-Za-z0-9.])"                                         # Dot material code
    r"|(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9]{0,11}[-_/][A-Za-z0-9]*\d[A-Za-z0-9_/-]*(?![A-Za-z0-9])"      # EXC_008, S7-1500, PBA430-BB30
    r"|(?<![A-Za-z0-9])[A-Za-z]{1,10}\d+[A-Za-z0-9]*\s+[A-Za-z0-9]*\d[A-Za-z0-9]*(?![A-Za-z0-9])"       # S7 1500, PBA430 BB30, PBA43O BB30
    r"|(?<![A-Za-z0-9])[A-Z]{2,6}\s+(?!(?:19|20)\d{2}(?![A-Za-z0-9]))\d{2,5}[A-Za-z]?(?![A-Za-z0-9])"   # EXC 008, RS 485
    r"|(?<![A-Za-z0-9])[A-Za-z]{1,10}\d{2,}[A-Za-z0-9]*(?![A-Za-z0-9])"                                 # BOM000089, RS485, IP54, S71500
    r")"
)
# Exclude bare version strings like v1.0 / v2.1 from code tokens (handled by phase/version detector)
_RE_VERSION_ONLY = re.compile(r"^v\d+(?:\.\d+)+$", re.IGNORECASE)
# Exclude page/slide markers like P42 / P45-P47 / P45-47
_RE_PAGE_MARKER = re.compile(r"^p\d{1,4}(?:-p?\d{1,4})?$", re.IGNORECASE)
# Exclude non-equipment prefix + count phrases like "PPT 50", "DOC 16", "MES 100"
_NON_CODE_SPACE_PREFIXES = frozenset({"ppt", "pptx", "pdf", "doc", "docx", "mes", "erp", "wms", "qms", "plm", "aps", "eam", "eap", "scada"})

_SYSTEM_MODULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("MES", re.compile(r"(?<![A-Za-z])mes(?![A-Za-z])", re.IGNORECASE)),
    ("WMS", re.compile(r"(?<![A-Za-z])wms(?![A-Za-z])", re.IGNORECASE)),
    ("ERP", re.compile(r"(?<![A-Za-z])erp(?![A-Za-z])", re.IGNORECASE)),
    ("QMS", re.compile(r"(?<![A-Za-z])qms(?![A-Za-z])", re.IGNORECASE)),
    ("PLM", re.compile(r"(?<![A-Za-z])plm(?![A-Za-z])", re.IGNORECASE)),
    ("APS", re.compile(r"(?<![A-Za-z])aps(?![A-Za-z])", re.IGNORECASE)),
    ("SCADA", re.compile(r"(?<![A-Za-z])scada(?![A-Za-z])", re.IGNORECASE)),
    ("EAM", re.compile(r"(?<![A-Za-z])eam(?![A-Za-z])", re.IGNORECASE)),
    ("EAP", re.compile(r"(?<![A-Za-z])eap(?![A-Za-z])", re.IGNORECASE)),
    ("SECS/GEM", re.compile(r"secs[\s/_-]*gem|secsgem", re.IGNORECASE)),
)


@dataclass(frozen=True)
class _DocTypeRule:
    key: str
    label: str
    query_re: re.Pattern[str]
    coverage_re: re.Pattern[str]
    hint_template: str


_DOC_TYPE_RULES: tuple[_DocTypeRule, ...] = (
    _DocTypeRule(
        key="pricing",
        label="商务报价/预算",
        query_re=re.compile(r"报价|价格|多少钱|单价|总价|预算|投资估算|费用清单|造价|商务标|合同额|采购成本"),
        coverage_re=re.compile(
            r"报价|价格|多少钱|单价|总价|预算|投资估算|费用清单|造价|商务标|合同额|采购成本"
            r"|万元|亿元|rmb|￥|¥|含税|未税|小计|合计金额|费用合计|成本估算|经费|报价表|价格表",
            re.IGNORECASE,
        ),
        hint_template=(
            "问题涉及【商务报价/预算】，但当前检索范围及召回片段未见报价表、费用清单或金额条目"
            "（主要为技术方案资料）；如原文无明确价格依据，请直接说明缺失，切勿推算报价。"
        ),
    ),
    _DocTypeRule(
        key="warranty_sla",
        label="维保/售后条款",
        query_re=re.compile(r"维保|质保期|质保年限|售后服务|免费维护|驻场服务|保修期|(?<![A-Za-z])SLA(?![A-Za-z])", re.IGNORECASE),
        coverage_re=re.compile(
            r"维保|质保期|质保年限|售后服务|免费维护|驻场服务|保修期|(?<![A-Za-z])SLA(?![A-Za-z])"
            r"|保修|维护期|售后支持|故障响应|响应时间|服务期限|质保金|7\s*[x×*]\s*24",
            re.IGNORECASE,
        ),
        hint_template=(
            "问题涉及【维保/售后条款】，但当前检索范围及召回片段未见相关服务期限或响应条款，"
            "请勿凭外部常识补全质保年限或 SLA 承诺。"
        ),
    ),
    _DocTypeRule(
        key="contract_payment",
        label="合同/付款商务条款",
        query_re=re.compile(r"付款方式|付款比例|合同条款|违约金|商务条款|付款节点"),
        coverage_re=re.compile(
            r"付款方式|付款比例|合同条款|违约金|商务条款|付款节点|预付款|验收款|尾款|质保金|结算方式|违约责任"
        ),
        hint_template=(
            "问题涉及【合同/付款商务条款】，但当前检索范围及召回片段未见付款比例或商务条款，"
            "如原文未提及请直接说明缺失。"
        ),
    ),
    _DocTypeRule(
        key="fault_manual",
        label="故障码/报警代码说明",
        query_re=re.compile(r"故障码|报警码|报警代码|报错码|报错代码|错误码|异常码"),
        coverage_re=re.compile(
            r"故障码|报警码|报警代码|报错码|报错代码|错误码|异常码|故障代码|报警号"
            r"|error\s*code|alarm\s*code|(?<![A-Za-z0-9])(?:exc|err|alm)[-_]?\d+(?![A-Za-z0-9])"
            r"|(?<![A-Za-z0-9])f-\d{3,}(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        hint_template=(
            "问题询问【故障码/报警代码】，但当前召回片段中未见明确的故障码定义表，"
            "回答时请严格核对原文是否存在具体故障码条目。"
        ),
    ),
)

# Inline citation matcher mirroring frontend/src/utils/citations.ts
_RE_INLINE_CITE = re.compile(
    r"`?\[([^\[\]\n]{2,160}?)\s+"
    r"((?:(?:P\.?\s*|Slide\s*)(?:\d+(?:\s*-\s*(?:P\.?\s*|Slide\s*)?\d+)?|\?)(?:\s+[^\[\]\n]{1,36})?)"
    r"|(?:§[^\[\]\n]{1,60}))\]`?",
    re.IGNORECASE,
)


def extract_phases_and_versions(text: str) -> list[str]:
    """Extract normalized project phases (一期..五期) and explicit dotted versions (v2.0)."""
    if not text:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for m in _RE_PHASE.finditer(text):
        norm = _CN_PHASE_MAP.get(m.group(1), f"{m.group(1)}期")
        if norm not in seen:
            seen.add(norm)
            out.append(norm)
    for m in _RE_VERSION.finditer(text):
        ver = m.group(1).lower()
        if ver not in seen:
            seen.add(ver)
            out.append(ver)
    return out


def normalize_code_ocr(token: str) -> str:
    """Normalize an industrial code/model with separator stripping and OCR lookalike folding."""
    s = unicodedata.normalize("NFKC", token or "").lower()
    s = re.sub(r"[\s\-_/]+", "", s)
    # Fold common OCR confusions (O->0, I/l->1) while preserving surrounding letters in prefix
    return s.translate(str.maketrans({"o": "0", "i": "1", "l": "1"}))


def _alpha_prefix(token: str) -> str:
    s = unicodedata.normalize("NFKC", token or "").lower()
    m = re.match(r"^([a-z]+)", s)
    return m.group(1) if m else ""


def extract_strong_codes(text: str) -> list[str]:
    """Extract specific alphanumeric-with-digit codes/models (e.g. EXC_008, S7-1500, PBA430 BB30, F-99999)."""
    if not text:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for m in _RE_STRONG_CODE.finditer(text):
        raw = re.sub(r"\s+", " ", m.group(0).strip())
        if not raw or _RE_VERSION_ONLY.match(raw) or _RE_PAGE_MARKER.match(raw):
            continue
        if " " in raw and raw.split(" ", 1)[0].lower() in _NON_CODE_SPACE_PREFIXES:
            continue
        key = raw.lower()
        if key not in seen:
            seen.add(key)
            out.append(raw)
    return out


def extract_system_modules(text: str) -> list[str]:
    """Extract canonical industrial system module identifiers (MES/WMS/ERP/...)."""
    if not text:
        return []
    found: list[str] = []
    for name, pat in _SYSTEM_MODULES:
        if pat.search(text):
            found.append(name)
    return found


def _compact_ocr_haystack(text: str) -> str:
    """Compact ASCII/alphanumeric spans inside text with OCR folding for tolerant code lookup."""
    s = unicodedata.normalize("NFKC", text or "").lower()
    s = re.sub(r"[\s\-_/]+", "", s)
    return s.translate(str.maketrans({"o": "0", "i": "1", "l": "1"}))


# ============================================================
# 2. Part F: Document-Level & Entity Soft Alerts
# ============================================================


@dataclass(frozen=True)
class ScopeDocMeta:
    doc_id: str
    file_name: str
    category: str = ""
    rel_path: str = ""


@dataclass(frozen=True)
class SoftAlert:
    code: str
    dimension: str  # phase_version | doc_type | system_module | code_entity
    level: str  # warn | info
    requested: list[str]
    found_alternatives: list[str]
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "dimension": self.dimension,
            "level": self.level,
            "requested": list(self.requested),
            "found_alternatives": list(self.found_alternatives),
            "message": self.message,
        }


def detect_soft_alerts(
    question: str,
    selected: Sequence[RetrievedChunk],
    scope_docs: Sequence[ScopeDocMeta] | None = None,
) -> list[SoftAlert]:
    """Deterministically detect scope/entity gaps and emit non-blocking soft hints.

    Never hard-rejects: handles synonyms (doc types) and OCR/spacing variants (strong codes)
    so valid answers are not falsely suppressed while hard-negative mismatches are surfaced.
    """
    if not question or not selected:
        return []

    alerts: list[SoftAlert] = []

    selected_text = "\n".join(
        f"{c.doc_name} {c.category} {c.section_path}\n{c.content}" for c in selected
    )
    scope_meta_text = "\n".join(
        f"{d.file_name} {d.category} {d.rel_path}" for d in (scope_docs or ())
    )
    has_scope_meta = bool(scope_docs)

    # F1: Phase / Version mismatch (e.g., asking 二期 when only 一期 exists)
    q_phases = extract_phases_and_versions(question)
    if q_phases:
        sel_phases = set(extract_phases_and_versions(selected_text))
        scope_phases = set(extract_phases_and_versions(scope_meta_text)) if has_scope_meta else set()
        missing_in_selected = [p for p in q_phases if p not in sel_phases]
        if missing_in_selected:
            missing_in_scope = [p for p in missing_in_selected if p not in scope_phases] if has_scope_meta else missing_in_selected
            raw_alts = sorted(sel_phases - set(q_phases))
            # Match version alternatives (v1.1) to version queries (v2.0) and phase alternatives (一期) to phase queries (二期)
            req_all_versions = all(p.startswith("v") for p in missing_in_selected)
            req_all_phases = all(p.endswith("期") for p in missing_in_selected)
            if req_all_versions:
                same_kind_alts = [a for a in raw_alts if a.startswith("v")]
                alt_phases = same_kind_alts or raw_alts
            elif req_all_phases:
                same_kind_alts = [a for a in raw_alts if a.endswith("期")]
                alt_phases = same_kind_alts or raw_alts
            else:
                alt_phases = raw_alts
            req_str = "、".join(missing_in_selected)
            if alt_phases:
                alt_str = "、".join(alt_phases[:4])
                scope_note = (
                    "当前检索范围的文档及召回片段中均未出现"
                    if len(missing_in_scope) == len(missing_in_selected) and has_scope_meta
                    else "本次召回片段中未出现"
                )
                alerts.append(
                    SoftAlert(
                        code="phase_mismatch",
                        dimension="phase_version",
                        level="warn",
                        requested=missing_in_selected,
                        found_alternatives=alt_phases[:4],
                        message=(
                            f"问题提及【{req_str}】，但{scope_note}【{req_str}】"
                            f"（仅命中【{alt_str}】），请核对是否为不同阶段/版本，严禁混淆。"
                        ),
                    )
                )
            else:
                scope_note = (
                    "当前检索范围文档及召回片段中均未显式出现"
                    if len(missing_in_scope) == len(missing_in_selected) and has_scope_meta
                    else "本次召回片段中未显式出现"
                )
                alerts.append(
                    SoftAlert(
                        code="phase_missing",
                        dimension="phase_version",
                        level="info",
                        requested=missing_in_selected,
                        found_alternatives=[],
                        message=f"{scope_note}【{req_str}】标识，回答时请注意核实适用阶段/版本。",
                    )
                )

    # F2: Document type / commercial attribute gap (with full synonym coverage)
    combined_for_doctype = f"{scope_meta_text}\n{selected_text}" if has_scope_meta else selected_text
    for rule in _DOC_TYPE_RULES:
        if rule.query_re.search(question) and not rule.coverage_re.search(combined_for_doctype):
            alerts.append(
                SoftAlert(
                    code="doc_type_missing",
                    dimension="doc_type",
                    level="warn",
                    requested=[rule.label],
                    found_alternatives=[],
                    message=rule.hint_template,
                )
            )

    # F3: System module gap (e.g., asking WMS when retrieved chunks only cover MES)
    q_modules = extract_system_modules(question)
    if q_modules:
        sel_modules = set(extract_system_modules(selected_text))
        scope_modules = set(extract_system_modules(scope_meta_text)) if has_scope_meta else set()
        missing_mods = [m for m in q_modules if m not in sel_modules]
        if missing_mods:
            alt_mods = sorted(sel_modules - set(q_modules))
            req_str = "、".join(missing_mods)
            missing_in_scope = [m for m in missing_mods if m not in scope_modules] if has_scope_meta else []
            prefix = (
                f"当前检索范围未见【{req_str}】相关分类/文档，且召回片段未命中"
                if has_scope_meta and len(missing_in_scope) == len(missing_mods)
                else f"本次召回片段中未命中【{req_str}】"
            )
            alt_suffix = f"（主要命中【{'、'.join(alt_mods[:4])}】）" if alt_mods else ""
            alerts.append(
                SoftAlert(
                    code="module_missing",
                    dimension="system_module",
                    level="warn" if alt_mods else "info",
                    requested=missing_mods,
                    found_alternatives=alt_mods[:4],
                    message=f"{prefix}{alt_suffix}，请核实系统边界，切勿将其他系统的功能或接口张冠李戴。",
                )
            )

    # F4: Strong industrial code/model tolerant check (with OCR/spacing normalization)
    q_codes = extract_strong_codes(question)
    if q_codes:
        sel_codes = extract_strong_codes(selected_text)
        sel_code_norms = {normalize_code_ocr(c) for c in sel_codes}
        compact_haystack = _compact_ocr_haystack(selected_text)

        missing_codes: list[str] = []
        seen_missing_norms: set[str] = set()
        neighbor_alts: list[str] = []
        seen_alts: set[str] = set()

        for qc in q_codes:
            qn = normalize_code_ocr(qc)
            if not qn:
                continue
            if qn in sel_code_norms or qn in compact_haystack:
                continue
            if qn not in seen_missing_norms:
                seen_missing_norms.add(qn)
                missing_codes.append(qc)
            q_pref = _alpha_prefix(qc)
            if q_pref:
                for sc in sel_codes:
                    if _alpha_prefix(sc) == q_pref and normalize_code_ocr(sc) != qn:
                        skey = normalize_code_ocr(sc)
                        if skey not in seen_alts:
                            seen_alts.add(skey)
                            neighbor_alts.append(sc)

        if missing_codes:
            req_str = "、".join(missing_codes)
            if neighbor_alts:
                alt_str = "、".join(neighbor_alts[:5])
                alerts.append(
                    SoftAlert(
                        code="code_entity_mismatch",
                        dimension="code_entity",
                        level="warn",
                        requested=missing_codes,
                        found_alternatives=neighbor_alts[:5],
                        message=(
                            f"问题询问的编码/型号【{req_str}】在召回片段中未出现，"
                            f"仅发现近似编码【{alt_str}】；严禁将近似编码的说明套用到【{req_str}】上。"
                        ),
                    )
                )
            else:
                alerts.append(
                    SoftAlert(
                        code="code_missing",
                        dimension="code_entity",
                        level="info",
                        requested=missing_codes,
                        found_alternatives=[],
                        message=(
                            f"问题中的特定编码/型号【{req_str}】未在召回片段中直接命中，"
                            "请核对是否存在写法变体；若原文无对应内容，严禁编造。"
                        ),
                    )
                )

    return alerts


def format_soft_alerts_prompt(alerts: Sequence[SoftAlert]) -> str:
    """Format soft alerts into an isolated <retrieval_notices> prompt block."""
    if not alerts:
        return ""
    lines = [f"- [{a.dimension}/{a.level}] {a.message}" for a in alerts]
    return (
        "<retrieval_notices>\n"
        "以下为系统基于当前检索范围与召回片段自动生成的核对提醒（仅作防误判提示，不构成硬性拒答；"
        "若原文确有同义表述或明确对应证据请正常作答，若确实缺失则必须明确指出缺失，严禁张冠李戴）：\n"
        + "\n".join(lines)
        + "\n</retrieval_notices>"
    )


# ============================================================
# 3. Part E: Quote-First <evidence_check> Parsing & Verification
# ============================================================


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


def parse_evidence_response(raw_text: str) -> tuple[dict[str, Any] | None, str, str | None]:
    """Extract optional leading <evidence_check>...</evidence_check> JSON block and return clean answer Markdown."""
    text = (raw_text or "").strip()
    if not text:
        return None, "", None

    open_idx = text.find(EVIDENCE_OPEN_TAG)
    if open_idx < 0 or open_idx > 40:
        return None, text, None

    close_idx = text.find(EVIDENCE_CLOSE_TAG, open_idx + len(EVIDENCE_OPEN_TAG))
    if close_idx < 0:
        # Unclosed block: do not leak raw XML/JSON to end user if trailing body exists; otherwise keep raw safely
        return None, text, "unclosed_evidence_block"

    inner = text[open_idx + len(EVIDENCE_OPEN_TAG) : close_idx].strip()
    body = (text[:open_idx] + text[close_idx + len(EVIDENCE_CLOSE_TAG) :]).strip()

    # Strip optional fenced code wrapper ```json ... ```
    inner_clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", inner, flags=re.IGNORECASE).strip()
    m = re.search(r"\{.*\}", inner_clean, re.DOTALL)
    if not m:
        return None, body, "missing_json_object"

    try:
        parsed = json.loads(m.group(0))
    except Exception as exc:
        return None, body, f"json_decode_error:{type(exc).__name__}"

    if not isinstance(parsed, dict):
        return None, body, "non_object_json"
    return parsed, body, None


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


# ============================================================
# 4. Streaming Splitter for <evidence_check>...</evidence_check>
# ============================================================


class EvidenceStreamSplitter:
    """State-machine splitter that buffers only a leading <evidence_check> block before streaming Markdown.

    Falls back immediately to pass-through streaming if output does not begin with <evidence_check>,
    so responses without the block incur zero extra buffering latency.
    """

    def __init__(self, max_block_chars: int = MAX_EVIDENCE_BLOCK_CHARS) -> None:
        self._max_block_chars = max_block_chars
        self._state: str = "detecting"  # detecting | collecting | streaming
        self._buf: str = ""
        self._body_started: bool = False
        self.evidence_obj: dict[str, Any] | None = None
        self.parse_error: str | None = None
        self.block_completed: bool = False
        self.body_chunks: list[str] = []

    def _emit_body(self, text: str) -> list[str]:
        if not self._body_started:
            text = text.lstrip("\r\n")
            if not text:
                return []
            self._body_started = True
        if not text:
            return []
        self.body_chunks.append(text)
        return [text]

    def feed(self, piece: str) -> list[str]:
        if not piece:
            return []

        if self._state == "streaming":
            return self._emit_body(piece)

        self._buf += piece

        if self._state == "detecting":
            stripped = self._buf.lstrip()
            if not stripped:
                return []
            if EVIDENCE_OPEN_TAG.startswith(stripped):
                # Still potentially receiving "<evidence_check>"
                if stripped == EVIDENCE_OPEN_TAG:
                    self._state = "collecting"
                return []
            if stripped.startswith(EVIDENCE_OPEN_TAG):
                self._state = "collecting"
                # Fall through to check if close tag already arrived in same chunk
            else:
                # Output is plain Markdown / refusal without <evidence_check>; flush immediately
                self._state = "streaming"
                out = self._buf
                self._buf = ""
                return self._emit_body(out)

        if self._state == "collecting":
            close_idx = self._buf.find(EVIDENCE_CLOSE_TAG)
            if close_idx >= 0:
                raw_block = self._buf[: close_idx + len(EVIDENCE_CLOSE_TAG)]
                remainder = self._buf[close_idx + len(EVIDENCE_CLOSE_TAG) :].lstrip("\r\n")
                self.evidence_obj, _, self.parse_error = parse_evidence_response(raw_block)
                self.block_completed = True
                self._state = "streaming"
                self._buf = ""
                return self._emit_body(remainder)

            if len(self._buf) > self._max_block_chars:
                # Safety bailout: unclosed oversized block -> stop buffering
                self.parse_error = "evidence_block_overflow"
                self._state = "streaming"
                out = self._buf
                self._buf = ""
                return self._emit_body(out)

        return []

    def finish(self) -> list[str]:
        if self._state == "streaming" or not self._buf:
            return []
        if self._state == "collecting":
            self.parse_error = self.parse_error or "unclosed_evidence_block"
        out = self._buf
        self._buf = ""
        self._state = "streaming"
        return self._emit_body(out)

    @property
    def full_body(self) -> str:
        return "".join(self.body_chunks).strip()
