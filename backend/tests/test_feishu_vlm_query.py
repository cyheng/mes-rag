"""Direct unit tests for app.feishu.vlm_query real extraction contract (M5)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image

from app.feishu.vlm_query import (
    MAX_USER_IMAGE_BYTES,
    extract_question_from_image,
    normalize_image_to_data_url,
)
from app.llm_gateway.model_gateway import ChatResult


def _png_bytes(mode: str = "RGBA", size: tuple[int, int] = (32, 16)) -> bytes:
    color: Any = (255, 0, 0, 128) if mode == "RGBA" else (255, 255, 255)
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return buf.getvalue()


def _decode_data_url(data_url: str) -> Image.Image:
    assert data_url.startswith("data:image/png;base64,")
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return Image.open(io.BytesIO(raw))


def _gateway_with_content(content: str) -> MagicMock:
    gateway = MagicMock()
    gateway.chat = AsyncMock(
        return_value=ChatResult(
            content=content,
            model="vlm-test",
            prompt_tokens=10,
            completion_tokens=10,
            latency_ms=10,
        )
    )
    return gateway


def test_normalize_image_handles_rgba_exif_and_max_side() -> None:
    rgba_url = normalize_image_to_data_url(_png_bytes("RGBA", (32, 16)))
    with _decode_data_url(rgba_url) as im:
        assert im.mode == "RGB"
        assert im.size == (32, 16)

    buf = io.BytesIO()
    exif = Image.Exif()
    exif[274] = 6  # rotate 90 degrees
    Image.new("RGB", (40, 20), (240, 240, 240)).save(buf, format="JPEG", exif=exif)
    exif_url = normalize_image_to_data_url(buf.getvalue())
    with _decode_data_url(exif_url) as im:
        assert im.size == (20, 40)

    big_url = normalize_image_to_data_url(_png_bytes("RGB", (200, 100)), max_side=32)
    with _decode_data_url(big_url) as im:
        assert max(im.size) <= 32


@pytest.mark.asyncio
async def test_extract_question_from_image_success_and_mixed_text() -> None:
    payload = {
        "readable": True,
        "device_model": "S7-1500",
        "fault_code": "EXC_005",
        "error_text": "伺服驱动器报警",
        "params_or_symptom": "运行中跳闸",
        "suggested_question": "S7-1500 报 EXC_005 如何处理",
    }
    gateway = _gateway_with_content(json.dumps(payload, ensure_ascii=False))
    res = await extract_question_from_image(gateway, _png_bytes(), user_text="现场设备跳闸")

    assert res.ok is True
    assert res.reason == ""
    assert "型号 S7-1500" in res.extracted_summary
    assert "故障码 EXC_005" in res.extracted_summary
    assert "设备型号：S7-1500" in res.search_question
    assert "故障码：EXC_005" in res.search_question
    assert "用户补充：现场设备跳闸" in res.search_question

    gateway.chat.assert_awaited_once()
    call = gateway.chat.await_args
    assert call.kwargs["role"] == "vlm_hd"
    assert call.kwargs["scene"] == "feishu_vlm_query"
    assert call.kwargs["temperature"] == 0.1
    assert call.kwargs["max_tokens"] == 800
    messages = call.kwargs["messages"]
    content = messages[0]["content"]
    assert content[0]["type"] == "text"
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")


@pytest.mark.asyncio
async def test_extract_question_from_image_blurry_empty_and_invalid() -> None:
    blurry_gateway = _gateway_with_content(
        json.dumps({"readable": False, "device_model": "", "fault_code": ""})
    )
    blurry = await extract_question_from_image(blurry_gateway, _png_bytes())
    assert blurry.ok is False
    assert blurry.reason == "blurry_or_irrelevant"

    empty_gateway = _gateway_with_content(
        json.dumps(
            {
                "readable": True,
                "device_model": "",
                "fault_code": "",
                "error_text": "",
                "params_or_symptom": "",
                "suggested_question": "",
            }
        )
    )
    empty = await extract_question_from_image(empty_gateway, _png_bytes())
    assert empty.ok is False
    assert empty.reason == "blurry_or_irrelevant"

    invalid_gateway = _gateway_with_content("{}")
    invalid = await extract_question_from_image(invalid_gateway, b"not-an-image")
    assert invalid.ok is False
    assert invalid.reason == "invalid_image"
    invalid_gateway.chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_extract_question_from_image_unreadable_with_user_text_uses_text() -> None:
    gateway = _gateway_with_content(
        json.dumps(
            {
                "readable": False,
                "device_model": "S7-1500",
                "fault_code": "EXC_005",
                "error_text": "",
                "params_or_symptom": "",
                "suggested_question": "",
            }
        )
    )
    res = await extract_question_from_image(gateway, _png_bytes(), user_text="现场设备一直报警")
    assert res.ok is True
    assert "现场设备一直报警" in res.search_question
    assert "S7-1500" not in res.search_question
    assert "EXC_005" not in res.search_question
    assert "没认出" in res.extracted_summary


def _huge_png_header(width: int = 10_000, height: int = 10_000) -> bytes:
    import struct
    import zlib

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    return sig + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")


@pytest.mark.asyncio
async def test_extract_question_from_image_rejects_pixel_bomb() -> None:
    gateway = _gateway_with_content("{}")
    res = await extract_question_from_image(gateway, _huge_png_header(), user_text="补充问题")
    assert res.ok is False
    assert res.reason == "image_too_large"
    gateway.chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_extract_question_from_image_empty_fields_with_user_text() -> None:
    gateway = _gateway_with_content(
        json.dumps(
            {
                "readable": True,
                "device_model": "",
                "fault_code": "",
                "error_text": "",
                "params_or_symptom": "",
                "suggested_question": "",
            }
        )
    )
    res = await extract_question_from_image(gateway, _png_bytes(), user_text="现场设备异响")
    assert res.ok is True
    assert res.extracted_summary == "图里没认出有效文字，直接按补充的问题查资料"
    assert "已提取图片关键信息" not in res.extracted_summary
    assert "用户补充：现场设备异响" in res.search_question


@pytest.mark.asyncio
async def test_extract_question_from_image_too_large_and_timeout() -> None:
    gateway = _gateway_with_content("{}")
    too_large = await extract_question_from_image(gateway, b"x" * (MAX_USER_IMAGE_BYTES + 1))
    assert too_large.ok is False
    assert too_large.reason == "image_too_large"
    gateway.chat.assert_not_awaited()

    slow_gateway = MagicMock()

    async def slow_chat(*args: Any, **kwargs: Any):
        await asyncio.sleep(0.5)
        return ChatResult(content="{}", model="vlm-test", prompt_tokens=1, completion_tokens=1, latency_ms=500)

    slow_gateway.chat = slow_chat
    timed_out = await extract_question_from_image(slow_gateway, _png_bytes(), timeout_sec=0.01)
    assert timed_out.ok is False
    assert timed_out.reason == "timeout"


@pytest.mark.asyncio
async def test_extract_question_from_image_vlm_error_and_fenced_json() -> None:
    error_gateway = MagicMock()
    error_gateway.chat = AsyncMock(side_effect=RuntimeError("provider down"))
    failed = await extract_question_from_image(error_gateway, _png_bytes())
    assert failed.ok is False
    assert failed.reason == "vlm_error"

    fenced = _gateway_with_content(
        '```json\n{"readable": true, "device_model": "X-1", "fault_code": "E01"}\n```'
    )
    res = await extract_question_from_image(fenced, _png_bytes())
    assert res.ok is True
    assert "型号 X-1" in res.extracted_summary
    assert "故障码：E01" in res.search_question


@pytest.mark.asyncio
async def test_extract_question_from_image_screen_glare_notes() -> None:
    # Partial glare: readable fields extracted and glare warning surfaced in summary.
    partial_glare = _gateway_with_content(
        json.dumps(
            {
                "readable": True,
                "device_model": "ICS669d",
                "fault_code": "",
                "error_text": "串口通信超时",
                "params_or_symptom": "",
                "suggested_question": "ICS669d 串口通信超时如何排查",
                "glare_or_blur_note": "屏幕局部反光，秤台型号部分未看清",
            },
            ensure_ascii=False,
        )
    )
    res_partial = await extract_question_from_image(partial_glare, _png_bytes())
    assert res_partial.ok is True
    assert "型号 ICS669d" in res_partial.extracted_summary
    assert "注意：屏幕局部反光，秤台型号部分未看清" in res_partial.extracted_summary

    # Severe glare: rejected with glare reason preserved for user guidance.
    severe_glare = _gateway_with_content(
        json.dumps(
            {
                "readable": False,
                "device_model": "",
                "fault_code": "",
                "error_text": "",
                "glare_or_blur_note": "屏幕大面积反光过曝，型号与故障码均无法辨认",
            },
            ensure_ascii=False,
        )
    )
    res_severe = await extract_question_from_image(severe_glare, _png_bytes())
    assert res_severe.ok is False
    assert res_severe.reason == "blurry_or_irrelevant"
    assert "反光过曝" in res_severe.extracted_summary
