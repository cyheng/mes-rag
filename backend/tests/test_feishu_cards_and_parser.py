"""Unit tests for Feishu message parsing, citation selection and Card JSON 2.0 builders."""

from __future__ import annotations

import json
from typing import Any

from app.feishu.cards import (
    FEEDBACK_REASONS,
    MAX_ALERT_ITEMS,
    MAX_ALERT_MESSAGE_CHARS,
    MAX_BUTTON_LABEL_CHARS,
    MAX_CARD_BODY_CHARS,
    MAX_CARD_JSON_BYTES,
    MAX_SOURCE_BUTTONS,
    SAMPLE_QUESTIONS,
    build_final_answer_card,
    build_welcome_card,
    format_footer_metrics,
    resolve_card_mode,
)
from app.feishu.parser import parse_feishu_message, select_feishu_citations


def _walk(obj: Any):
    if isinstance(obj, dict):
        yield obj
        for value in obj.values():
            yield from _walk(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from _walk(item)


def _card_text(card: dict[str, Any]) -> str:
    return json.dumps(card, ensure_ascii=False)


def _action_values(card: dict[str, Any]) -> list[dict[str, Any]]:
    values: list[dict[str, Any]] = []
    for node in _walk(card):
        behaviors = node.get("behaviors")
        if isinstance(behaviors, list):
            for behavior in behaviors:
                if isinstance(behavior, dict) and isinstance(behavior.get("value"), dict):
                    values.append(behavior["value"])
    return values


def _templates(card: dict[str, Any]) -> list[str]:
    return [n["template"] for n in _walk(card) if "template" in n]


def _diag(**overrides: Any) -> dict[str, Any]:
    diag: dict[str, Any] = {
        "total_ms": 2800,
        "citation_mode": "direct",
        "soft_alerts": [],
        "grounding": {
            "has_evidence_block": True,
            "items": [{"quote": "a"}, {"quote": "b"}, {"quote": "c"}],
            "verified_quotes": 3,
            "entity_mismatches": 0,
            "summary_warnings": [],
        },
    }
    diag.update(overrides)
    return diag


def _citation(
    doc_name: str,
    locator: str,
    *,
    chunk_id: int = 1,
    doc_id: str = "doc-1",
    snippet: str = "原文片段",
) -> dict[str, Any]:
    return {
        "ref_no": chunk_id,
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "doc_name": doc_name,
        "locator_label": locator,
        "section_path": "",
        "chunk_type": "text",
        "snippet": snippet,
        "image_url": None,
        "related_images": [],
        "rerank_score": 0.9,
    }


def test_parse_text_and_commands() -> None:
    res = parse_feishu_message("text", json.dumps({"text": "  报 EXC_005 怎么排查  "}, ensure_ascii=False))
    assert res.kind == "text"
    assert res.text == "报 EXC_005 怎么排查"

    for text in ("帮助", " help ", "/HELP"):
        parsed = parse_feishu_message("text", json.dumps({"text": text}, ensure_ascii=False))
        assert parsed.kind == "command_help"

    for text in ("/new", "新对话", " 开启新对话 "):
        parsed = parse_feishu_message("text", json.dumps({"text": text}, ensure_ascii=False))
        assert parsed.kind == "command_new"


def test_parse_image_and_post_dual_formats() -> None:
    img = parse_feishu_message("image", json.dumps({"image_key": "img_001"}))
    assert img.kind == "image"
    assert img.image_keys == ["img_001"]

    flat_post = {
        "title": "设备报错",
        "content": [
            [{"tag": "text", "text": "开机报警"}],
            [{"tag": "img", "image_key": "img_post_1"}],
            [{"tag": "a", "text": "参考链接", "href": "https://example.invalid"}],
        ],
    }
    post = parse_feishu_message("post", json.dumps(flat_post, ensure_ascii=False))
    assert post.kind == "post_image"
    assert post.image_keys == ["img_post_1"]
    assert "开机报警" in post.text
    assert "参考链接" in post.text

    wrapped = {
        "zh_cn": {
            "title": "",
            "content": [
                [{"tag": "text", "text": "铭牌"}, {"tag": "img", "image_key": "img_post_2"}],
            ],
        }
    }
    post_zh = parse_feishu_message("post", json.dumps(wrapped, ensure_ascii=False))
    assert post_zh.kind == "post_image"
    assert post_zh.image_keys == ["img_post_2"]
    assert post_zh.text == "铭牌"

    text_only_post = parse_feishu_message(
        "post",
        json.dumps({"zh_cn": {"title": "标题", "content": [[{"tag": "text", "text": "正文"}]]}}, ensure_ascii=False),
    )
    assert text_only_post.kind == "text"
    assert "正文" in text_only_post.text

    help_post = parse_feishu_message(
        "post",
        json.dumps({"content": [[{"tag": "text", "text": "帮助"}]]}, ensure_ascii=False),
    )
    assert help_post.kind == "command_help"

    for kind in ("file", "audio", "video", "sticker", "location"):
        unsupported = parse_feishu_message(kind, json.dumps({"file_key": "f1"}))
        assert unsupported.kind == "unsupported"


def test_select_feishu_citations_dedupe_and_order() -> None:
    citations = [
        _citation("方案A.pdf", "P42", chunk_id=1),
        _citation("方案A.pdf", "P42", chunk_id=2),  # duplicate page
        _citation("方案A.pdf", "P45", chunk_id=3),
        _citation("方案B.pdf", "P1", chunk_id=4, doc_id="doc-2"),
        _citation("方案C.pdf", "P2", chunk_id=5, doc_id="doc-3"),
        _citation("方案D.pdf", "P3", chunk_id=6, doc_id="doc-4"),
    ]
    answer = (
        "先看 [方案A.pdf P45]，再看 [方案A.pdf P42] 和 [方案A.pdf P42]，"
        "然后 [方案B.pdf P1]、[方案C.pdf P2]、[方案D.pdf P3]。"
    )
    selected = select_feishu_citations(answer, citations, approximate=False, max_total=5)
    assert [(c["doc_name"], c["locator_label"]) for c in selected] == [
        ("方案A.pdf", "P45"),
        ("方案A.pdf", "P42"),
        ("方案B.pdf", "P1"),
        ("方案C.pdf", "P2"),
        ("方案D.pdf", "P3"),
    ]

    # Fallback to retrieval order when the answer has no inline citations.
    fallback = select_feishu_citations("没有角标", citations, approximate=False, max_total=5)
    assert [(c["doc_name"], c["locator_label"]) for c in fallback] == [
        ("方案A.pdf", "P42"),
        ("方案A.pdf", "P45"),
        ("方案B.pdf", "P1"),
        ("方案C.pdf", "P2"),
        ("方案D.pdf", "P3"),
    ]

    approx = select_feishu_citations(answer, citations, approximate=True, max_total=5)
    assert len(approx) == 3
    assert [(c["doc_name"], c["locator_label"]) for c in approx] == [
        ("方案A.pdf", "P42"),
        ("方案A.pdf", "P45"),
        ("方案B.pdf", "P1"),
    ]


def test_card_three_states_blue_yellow_grey() -> None:
    blue = build_final_answer_card(
        message_id="msg-1",
        conversation_id="conv-1",
        answer_md="报 EXC_005 时，按以下步骤排查。",
        rejected=False,
        reject_stage=None,
        diagnostics=_diag(),
        top1_image_key="img_top1",
        top1_label="方案A.pdf P42",
        source_buttons=[{"cite_idx": 1, "label": "方案A.pdf P45"}],
        public_web_base_url="http://192.168.2.6:8000",
    )
    assert blue["schema"] == "2.0"
    assert blue["config"]["update_multi"] is True
    assert "blue" in _templates(blue)
    blue_text = _card_text(blue)
    assert "img_top1" in blue_text
    assert "原话核验 3/3 通过 | 耗时 2.8s" in blue_text
    assert "方案A.pdf P45" in blue_text
    actions = _action_values(blue)
    assert any(a.get("action") == "view_source" and a.get("msg_id") == "msg-1" and a.get("cite_idx") == 1 for a in actions)
    assert any(a.get("action") == "fb_up" and a.get("msg_id") == "msg-1" for a in actions)
    assert any(a.get("action") == "fb_down_expand" and a.get("msg_id") == "msg-1" for a in actions)
    assert any(a.get("action") == "new_conv" for a in actions)
    assert "http://192.168.2.6:8000/?conversation_id=conv-1" in blue_text

    blue_warn = build_final_answer_card(
        message_id="msg-1",
        conversation_id="conv-1",
        answer_md="正文",
        rejected=False,
        reject_stage=None,
        diagnostics=_diag(
            soft_alerts=[{"level": "warn", "message": "资料仅提及一期，未提及二期。"}]
        ),
        top1_image_key="img_top1",
        top1_label="方案A.pdf P42",
    )
    assert "blue" in _templates(blue_warn)
    assert "img_top1" in _card_text(blue_warn)
    assert "核对提示" in _card_text(blue_warn)
    assert "资料仅提及一期，未提及二期。" in _card_text(blue_warn)

    yellow = build_final_answer_card(
        message_id="msg-2",
        conversation_id="conv-1",
        answer_md="现有文档仅记录了 EXC_005。",
        rejected=True,
        reject_stage="llm_self_check",
        diagnostics=_diag(
            total_ms=2100,
            citation_mode="approximate_reference",
            soft_alerts=[{"level": "warn", "message": "资料中仅提及 EXC_005，未提及所问的 EXC_008。"}],
            grounding={},
        ),
        top1_image_key="should_not_render",
        top1_label="方案A.pdf P42",
        source_buttons=[{"cite_idx": 0, "label": "方案A.pdf P42"}],
    )
    assert "yellow" in _templates(yellow)
    yellow_text = _card_text(yellow)
    assert "未找到直接依据（以下为近似参考）" in yellow_text
    assert "资料中仅提及 EXC_005，未提及所问的 EXC_008。" in yellow_text
    assert "should_not_render" not in yellow_text
    assert not [n for n in _walk(yellow) if n.get("tag") == "img"]
    yellow_actions = _action_values(yellow)
    assert any(a.get("action") == "view_source" and a.get("cite_idx") == 0 for a in yellow_actions)
    assert "耗时 2.1s" in yellow_text

    grey_scope = build_final_answer_card(
        message_id="msg-3",
        conversation_id="conv-1",
        answer_md="该问题与工业技术资料无关。",
        rejected=True,
        reject_stage="input_guard",
        diagnostics=_diag(total_ms=600, citation_mode="none", grounding={}),
        public_web_base_url="http://192.168.2.6:8000",
    )
    assert "grey" in _templates(grey_scope)
    scope_actions = _action_values(grey_scope)
    assert not any(a.get("action") in ("view_source", "fb_up", "fb_down_expand", "fb_down_submit") for a in scope_actions)
    assert any(a.get("action") == "new_conv" for a in scope_actions)
    assert "耗时 0.6s" in _card_text(grey_scope)
    # FR-FS-17 wins over D11's "only new conversation" wording when a Web URL is configured.
    assert "在 Web 端查看" in _card_text(grey_scope)
    assert "http://192.168.2.6:8000/?conversation_id=conv-1" in _card_text(grey_scope)

    grey_low = build_final_answer_card(
        message_id="msg-4",
        conversation_id="conv-1",
        answer_md="未找到相关依据。",
        rejected=True,
        reject_stage="rerank_threshold",
        diagnostics=_diag(total_ms=600, citation_mode="none", grounding={}),
    )
    assert "grey" in _templates(grey_low)
    low_actions = _action_values(grey_low)
    assert not any(a.get("action") == "view_source" for a in low_actions)
    assert any(a.get("action") == "fb_up" for a in low_actions)
    assert any(a.get("action") == "fb_down_expand" for a in low_actions)
    assert "原话核验" not in _card_text(grey_low)
    assert "耗时 0.6s" in _card_text(grey_low)


def test_card_feedback_expand_and_submitted_states() -> None:
    base = dict(
        message_id="msg-fb",
        conversation_id="conv-1",
        answer_md="正文",
        rejected=False,
        reject_stage=None,
        diagnostics=_diag(),
    )

    expand = build_final_answer_card(**base, feedback_state="expand_reasons")
    expand_actions = _action_values(expand)
    submitted = [a for a in expand_actions if a.get("action") == "fb_down_submit"]
    assert {a["reason"] for a in submitted} == {code for code, _ in FEEDBACK_REASONS}
    assert {code for code, _ in FEEDBACK_REASONS} == {
        "not_retrieved",
        "hallucination",
        "wrong_citation",
        "false_reject",
        "incomplete",
    }
    expand_text = _card_text(expand)
    for _, label in FEEDBACK_REASONS:
        assert label in expand_text
    # 5 reason buttons use flow layout instead of a cramped single fixed row.
    flow_rows = [
        n for n in _walk(expand)
        if n.get("tag") == "column_set" and n.get("flex_mode") == "flow"
    ]
    assert flow_rows
    flow_buttons = [
        c["elements"][0] for row in flow_rows for c in row.get("columns", [])
    ]
    assert len(flow_buttons) == 5

    up = build_final_answer_card(**base, feedback_state="submitted_up")
    assert "已反馈" in _card_text(up)
    assert "准确（已反馈）" in _card_text(up)
    assert not any(a.get("action") == "fb_up" for a in _action_values(up))
    disabled = [n for n in _walk(up) if n.get("tag") == "button" and n.get("disabled")]
    assert disabled

    down = build_final_answer_card(**base, feedback_state="submitted_down", feedback_reason_label="存在幻觉")
    down_text = _card_text(down)
    assert "已记录到错例监控" in down_text
    assert "存在幻觉" in down_text
    assert not any(a.get("action") == "fb_down_submit" for a in _action_values(down))
    disabled_down = [n for n in _walk(down) if n.get("tag") == "button" and n.get("disabled")]
    assert disabled_down


def test_card_source_buttons_hidden_when_message_id_missing() -> None:
    for rejected, reject_stage, citation_mode in (
        (False, None, "direct"),
        (True, "llm_self_check", "approximate_reference"),
    ):
        card = build_final_answer_card(
            message_id=None,
            conversation_id="conv-1",
            answer_md="正文",
            rejected=rejected,
            reject_stage=reject_stage,
            diagnostics=_diag(citation_mode=citation_mode, grounding={}),
            source_buttons=[{"cite_idx": 0, "label": "方案A.pdf P42"}],
        )
        actions = _action_values(card)
        assert not any(a.get("action") == "view_source" for a in actions)
        assert not any(a.get("action") == "fb_up" for a in actions)
        assert "标黄原页" not in _card_text(card)


def test_card_web_jump_button_visibility() -> None:
    kwargs = dict(
        message_id="msg-web",
        conversation_id="conv-9",
        answer_md="正文",
        rejected=False,
        reject_stage=None,
        diagnostics=_diag(),
    )
    with_url = build_final_answer_card(**kwargs, public_web_base_url="https://mes.example.com/")
    assert "https://mes.example.com/?conversation_id=conv-9" in _card_text(with_url)

    without_url = build_final_answer_card(**kwargs, public_web_base_url="")
    assert "在 Web 端查看" not in _card_text(without_url)

    bad_url = build_final_answer_card(**kwargs, public_web_base_url="ftp://bad.example.com")
    assert "在 Web 端查看" not in _card_text(bad_url)
    assert "ftp://bad.example.com" not in _card_text(bad_url)


def test_card_long_answer_truncation_guard() -> None:
    long_answer = "测试长回答内容" * 1250  # 10,000 chars
    assert len(long_answer) > MAX_CARD_BODY_CHARS
    card = build_final_answer_card(
        message_id="msg-long",
        conversation_id="conv-1",
        answer_md=long_answer,
        rejected=False,
        reject_stage=None,
        diagnostics=_diag(),
        top1_image_key="img_long",
        top1_label="长文档.pdf P1",
    )
    answer_elements = [
        n for n in _walk(card)
        if n.get("tag") == "markdown" and "测试长回答内容" in str(n.get("content") or "")
    ]
    assert len(answer_elements) == 1
    content = answer_elements[0]["content"]
    assert len(content) <= MAX_CARD_BODY_CHARS
    assert "回答内容较长，完整内容请前往 Web 端历史对话查看" in content
    assert len(json.dumps(card, ensure_ascii=False).encode("utf-8")) <= MAX_CARD_JSON_BYTES


def test_card_bounds_alerts_and_button_labels() -> None:
    diag = _diag(citation_mode="direct")
    diag["grounding"] = {"has_evidence_block": False, "summary_warnings": ["警告" + "长" * 3000 for _ in range(20)]}
    diag["soft_alerts"] = [{"code": f"A{i}", "level": "warn", "message": "告警" + "长" * 3000} for i in range(20)]
    source_buttons = [{"cite_idx": i, "label": "来源" + "长" * 1000} for i in range(20)]
    card = build_final_answer_card(
        message_id="msg-big",
        conversation_id="conv-1",
        answer_md="回答" * 5000,
        rejected=False,
        reject_stage=None,
        diagnostics=diag,
        top1_image_key="img_big",
        top1_label="标黄" + "长" * 1000,
        source_buttons=source_buttons,
        feedback_state="expand_reasons",
    )
    serialized = json.dumps(card, ensure_ascii=False).encode("utf-8")
    assert len(serialized) <= MAX_CARD_JSON_BYTES

    alert_md = next(
        (
            str(n.get("content") or "")
            for n in _walk(card)
            if n.get("tag") == "markdown" and "核对提示" in str(n.get("content") or "")
        ),
        "",
    )
    alert_lines = [line for line in alert_md.splitlines() if line.strip().startswith("- ")]
    assert 0 < len(alert_lines) <= MAX_ALERT_ITEMS
    assert all(len(line) <= MAX_ALERT_MESSAGE_CHARS + 2 for line in alert_lines)

    buttons = [n for n in _walk(card) if n.get("tag") == "button"]
    assert buttons
    assert all(len(str((b.get("text") or {}).get("content") or "")) <= MAX_BUTTON_LABEL_CHARS for b in buttons)
    view_actions = [a for a in _action_values(card) if a.get("action") == "view_source"]
    assert len(view_actions) <= MAX_SOURCE_BUTTONS


def test_welcome_card_no_real_vendor_names() -> None:
    card = build_welcome_card()
    assert "blue" in _templates(card)
    actions = _action_values(card)
    sample_actions = [a for a in actions if a.get("action") == "sample_q"]
    assert len(sample_actions) == 3
    assert {a.get("idx") for a in sample_actions} == {0, 1, 2}
    assert len(SAMPLE_QUESTIONS) == 3
    # Welcome sample questions are vertical standalone buttons (mobile-friendly).
    body_elements = card["body"]["elements"]
    sample_buttons = [
        el for el in body_elements
        if el.get("tag") == "button"
    ]
    assert len(sample_buttons) == 3
    assert not any(el.get("tag") == "column_set" for el in body_elements)
    text = _card_text(card)
    for q in SAMPLE_QUESTIONS:
        assert q in text
    for vendor in ("西门子", "Siemens", "华为", "三一", "博世", "富士康", "比亚迪"):
        assert vendor not in text


def test_format_footer_metrics() -> None:
    assert format_footer_metrics({"total_ms": 600}) == "耗时 0.6s"
    diag = _diag(total_ms=2800, entity_mismatches=2)
    diag["grounding"]["entity_mismatches"] = 2
    assert format_footer_metrics(diag) == "原话核验 3/3 通过（实体差异 2 处） | 耗时 2.8s"
    assert format_footer_metrics({}) == "耗时 0.0s"


def test_card_yellow_fallback_mode_shared_with_service() -> None:
    diag = _diag(citation_mode="")
    diag["grounding"] = {}
    assert resolve_card_mode(
        rejected=True,
        reject_stage="llm_self_check",
        diagnostics=diag,
        has_citations=True,
    ) == "yellow"
    assert resolve_card_mode(
        rejected=True,
        reject_stage="llm_self_check",
        diagnostics=diag,
        has_citations=False,
    ) == "grey"

    card = build_final_answer_card(
        message_id="msg-yf",
        conversation_id="conv-1",
        answer_md="资料仅记录了相似型号，以下为近似参考。",
        rejected=True,
        reject_stage="llm_self_check",
        diagnostics=diag,
        source_buttons=[{"cite_idx": 0, "label": "方案A.pdf P42"}],
    )
    assert "yellow" in _templates(card)
    assert any(
        a.get("action") == "view_source" and a.get("cite_idx") == 0
        for a in _action_values(card)
    )


def test_mobile_card_source_buttons_vertical_and_locator_first() -> None:
    from app.feishu.cards import build_streaming_card

    long_sources = [
        {"cite_idx": 1, "label": "20.1方案A-固体制剂MES方案（共174页）.pdf P142"},
        {"cite_idx": 2, "label": "20.1方案A-固体制剂MES方案（共174页）.pdf P143-145"},
        {"cite_idx": 3, "label": "3.3 2016年方案B业务流程优化与功能支撑（共34页）.pptx Slide 24-28"},
    ]
    raw_answer = (
        "先看总流程 [20.1方案A-固体制剂MES方案（共174页）.pdf P10-11]，"
        "再看案例 [20.1方案A-固体制剂MES方案（共174页）.pdf P142]，"
        "以及未上按钮的页 [20.1方案A-固体制剂MES方案（共174页）.pdf P99]。"
    )
    blue = build_final_answer_card(
        message_id="msg-mob",
        conversation_id="conv-1",
        answer_md=raw_answer,
        rejected=False,
        reject_stage=None,
        diagnostics=_diag(soft_alerts=[{"level": "warn", "message": "仅覆盖一期内容。"}]),
        top1_image_key="img_1",
        top1_label="20.1方案A-固体制剂MES方案（共174页）.pdf P10-11",
        source_buttons=long_sources,
    )
    body = blue["body"]["elements"]
    # Inline citations in answer body are compacted to ①/② badges and short locator pills.
    answer_md = next(
        el["content"] for el in body if el.get("tag") == "markdown" and "先看总流程" in el.get("content", "")
    )
    assert "`①`" in answer_md
    assert "`②`" in answer_md
    assert "`P99`" in answer_md
    assert "20.1方案A-固体制剂MES方案（共174页）.pdf" not in answer_md

    # Streaming card also compacts verbose inline citations to short locator pills.
    streaming = build_streaming_card(raw_answer)
    stream_text = _card_text(streaming)
    assert "`P10-11`" in stream_text
    assert "`P142`" in stream_text
    assert "20.1方案A-固体制剂MES方案（共174页）.pdf" not in stream_text

    # Source buttons must be top-level vertical buttons, numbered to match inline badges.
    source_btns = [
        el for el in body
        if el.get("tag") == "button"
        and any(b.get("value", {}).get("action") == "view_source" for b in el.get("behaviors") or [])
    ]
    assert len(source_btns) == 3
    assert all(el.get("width") == "fill" for el in source_btns)
    labels = [el["text"]["content"] for el in source_btns]
    assert labels[0].startswith("② P142 | ")
    assert labels[1].startswith("③ P143-145 | ")
    assert labels[2].startswith("④ Slide 24-28 | ")

    # Alert heading must break onto a new line before bullet items.
    alert_md = next(
        el["content"] for el in body if el.get("tag") == "markdown" and "核对提示" in el.get("content", "")
    )
    assert alert_md.startswith("**核对提示**：\n- ")

    # Yellow approximate reference card starts badges at ① and breaks alert lines.
    yellow = build_final_answer_card(
        message_id="msg-mob-y",
        conversation_id="conv-1",
        answer_md="近似参考 [20.1方案A-固体制剂MES方案（共174页）.pdf P142]。",
        rejected=True,
        reject_stage="llm_self_check",
        diagnostics=_diag(citation_mode="approximate_reference", soft_alerts=[{"level": "warn", "message": "缺少目标实体。"}], grounding={}),
        source_buttons=long_sources[:2],
    )
    y_body = yellow["body"]["elements"]
    y_answer_md = next(
        el["content"] for el in y_body if el.get("tag") == "markdown" and "近似参考" in el.get("content", "") and "点击对照原页" not in el.get("content", "")
    )
    assert "`①`" in y_answer_md
    assert "20.1方案A-固体制剂MES方案" not in y_answer_md
    y_source_btns = [
        el for el in y_body
        if el.get("tag") == "button"
        and any(b.get("value", {}).get("action") == "view_source" for b in el.get("behaviors") or [])
    ]
    assert len(y_source_btns) == 2
    assert all(el.get("width") == "fill" for el in y_source_btns)
    assert y_source_btns[0]["text"]["content"].startswith("① P142 | ")
    assert y_source_btns[1]["text"]["content"].startswith("② P143-145 | ")
    y_alert_md = next(
        el["content"] for el in y_body if el.get("tag") == "markdown" and "提示" in el.get("content", "")
    )
    assert y_alert_md.startswith("**提示**：\n- ")


def test_source_page_card_navigation_bounds_and_buttons() -> None:
    from app.feishu.cards import build_source_page_card

    # On origin page (middle of doc): prev & next enabled, "回到标黄页" disabled.
    mid = build_source_page_card(
        message_id="msg-1",
        cite_idx=2,
        doc_name="方案A.pdf",
        image_key="img_p42",
        page_no=42,
        origin_page=42,
        total_pages=100,
    )
    assert "第 42 / 100 页" in _card_text(mid)
    assert "标黄定位页" in _card_text(mid)
    assert "img_p42" in _card_text(mid)
    mid_btns = {b["text"]["content"]: b for b in _walk(mid) if b.get("tag") == "button"}
    assert not mid_btns["上一页"].get("disabled")
    assert mid_btns["回到标黄页"].get("disabled") is True
    assert not mid_btns["下一页"].get("disabled")
    assert mid_btns["上一页"]["behaviors"][0]["value"]["page"] == 41
    assert mid_btns["下一页"]["behaviors"][0]["value"]["page"] == 43

    # On page 1 (not origin): prev disabled, "回到标黄页" enabled & primary.
    first = build_source_page_card(
        message_id="msg-1",
        cite_idx=2,
        doc_name="方案A.pdf",
        image_key="img_p1",
        page_no=1,
        origin_page=3,
        total_pages=5,
    )
    first_btns = {b["text"]["content"]: b for b in _walk(first) if b.get("tag") == "button"}
    assert first_btns["上一页"].get("disabled") is True
    assert not first_btns["回到标黄页"].get("disabled")
    assert first_btns["回到标黄页"]["type"] == "primary"
    assert not first_btns["下一页"].get("disabled")

    # On last page: next disabled.
    last = build_source_page_card(
        message_id="msg-1",
        cite_idx=2,
        doc_name="方案A.pdf",
        image_key="img_p5",
        page_no=5,
        origin_page=3,
        total_pages=5,
    )
    last_btns = {b["text"]["content"]: b for b in _walk(last) if b.get("tag") == "button"}
    assert last_btns["下一页"].get("disabled") is True
