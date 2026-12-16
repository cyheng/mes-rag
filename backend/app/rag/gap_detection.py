"""Deterministic scope and entity gap detection (phase/version, doc type, system module, strong codes)."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.rag.models import RetrievedChunk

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
_RE_VERSION_ONLY = re.compile(r"^v\d+(?:\.\d+)+$", re.IGNORECASE)
_RE_PAGE_MARKER = re.compile(r"^p\d{1,4}(?:-p?\d{1,4})?$", re.IGNORECASE)
_NON_CODE_SPACE_PREFIXES = frozenset(
    {"ppt", "pptx", "pdf", "doc", "docx", "mes", "erp", "wms", "qms", "plm", "aps", "eam", "eap", "scada"}
)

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
    """Deterministically detect scope/entity gaps and emit non-blocking soft hints."""
    if not question or not selected:
        return []

    alerts: list[SoftAlert] = []
    selected_text = "\n".join(f"{c.doc_name} {c.category} {c.section_path}\n{c.content}" for c in selected)
    scope_meta_text = "\n".join(f"{d.file_name} {d.category} {d.rel_path}" for d in (scope_docs or ()))
    has_scope_meta = bool(scope_docs)

    # F1: Phase / Version mismatch
    q_phases = extract_phases_and_versions(question)
    if q_phases:
        sel_phases = set(extract_phases_and_versions(selected_text))
        scope_phases = set(extract_phases_and_versions(scope_meta_text)) if has_scope_meta else set()
        missing_in_selected = [p for p in q_phases if p not in sel_phases]
        if missing_in_selected:
            missing_in_scope = [p for p in missing_in_selected if p not in scope_phases] if has_scope_meta else missing_in_selected
            raw_alts = sorted(sel_phases - set(q_phases))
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

    # F2: Document type / commercial attribute gap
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

    # F3: System module gap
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

    # F4: Strong industrial code/model tolerant check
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
