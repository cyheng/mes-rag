"""Read device error screenshots or nameplate photos via ModelGateway vlm_hd."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import warnings
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageOps

from app.core.logging import get_logger
from app.llm_gateway.model_gateway import ModelGateway

logger = get_logger(__name__)

MAX_USER_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_IMAGE_PIXELS = 40_000_000  # reject decompression bombs before any full decode
VLM_EXTRACT_TIMEOUT_SEC = 30.0


class ImagePixelLimitError(ValueError):
    """Raised when an image header reports more pixels than we are willing to decode."""

_VLM_PROMPT = (
    "你是工业现场排障助手。请阅读用户上传的设备报错截图或设备铭牌照片，"
    "提取可用于知识库检索的关键信息。只输出一个严格 JSON 对象，不要输出 Markdown 代码块或额外说明。\n"
    "特别注意：现场屏幕拍照常有强反光、眩光、摩尔纹或局部遮挡。"
    "严禁对反光过曝、模糊或被遮挡看不清的字符进行猜测补全，看不清的字段必须留空。"
    "如果因强反光或模糊导致关键型号和报错文字都无法辨认，请将 readable 设为 false。\n"
    "JSON 字段要求：\n"
    '{\n  "readable": true 或 false（图片是否清晰且包含可识别的设备/报错信息）,\n'
    '  "device_model": "设备型号（仅填完全看清的完整型号），看不清或没有则空字符串",\n'
    '  "fault_code": "故障码/报警码/错误码（仅填完全看清的完整编码），看不清或没有则空字符串",\n'
    '  "error_text": "报错弹窗或屏幕上的关键报错文字，没有则空字符串",\n'
    '  "params_or_symptom": "参数名、异常现象或操作背景，没有则空字符串",\n'
    '  "suggested_question": "基于确认看清的图片内容生成的简洁中文检索问题，没有则空字符串",\n'
    '  "glare_or_blur_note": "若画面存在反光、眩光或遮挡导致部分文字未看清，用简短中文说明（如\'屏幕局部反光，型号部分未看清\'），清晰则空字符串"\n}'
)


@dataclass(frozen=True)
class VlmQueryResult:
    ok: bool
    extracted_summary: str
    search_question: str
    reason: str = ""


def normalize_image_to_data_url(image_bytes: bytes, max_side: int = 2048) -> str:
    """Normalize any supported image to RGB PNG/JPEG and return a data URL (never logged)."""
    if not image_bytes:
        raise ValueError("empty image")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            im = Image.open(io.BytesIO(image_bytes))
    except Image.DecompressionBombError as exc:
        raise ImagePixelLimitError("image exceeds pixel limit") from exc
    with im:
        width, height = im.size
        if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
            raise ImagePixelLimitError("image exceeds pixel limit")
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            rgba = im.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.split()[-1])
            im = background
        elif im.mode != "RGB":
            im = im.convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
        raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _parse_json_object(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if not raw:
        return {}
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except Exception as exc:
        logger.debug("Direct JSON parse failed for VLM response; attempting substring fallback: %s", exc)
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(raw[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception as exc:
            logger.debug("Fallback JSON parse failed for VLM response: %s", exc)
    return {}


def _clean_field(val: Any, limit: int = 200) -> str:
    if val is None:
        return ""
    s = re.sub(r"\s+", " ", str(val)).strip()
    if s.lower() in ("null", "none", "n/a", "na", "-"):
        return ""
    return s[:limit]


def _as_bool(val: Any, default: bool = True) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    s = str(val).strip().lower()
    if s in ("false", "0", "no", "off"):
        return False
    if s in ("true", "1", "yes", "on"):
        return True
    return default


async def extract_question_from_image(
    gateway: ModelGateway,
    image_bytes: bytes,
    user_text: str = "",
    timeout_sec: float = VLM_EXTRACT_TIMEOUT_SEC,
) -> VlmQueryResult:
    if len(image_bytes) > MAX_USER_IMAGE_BYTES:
        return VlmQueryResult(ok=False, extracted_summary="", search_question="", reason="image_too_large")

    try:
        data_url = await asyncio.to_thread(normalize_image_to_data_url, image_bytes)
    except ImagePixelLimitError:
        return VlmQueryResult(ok=False, extracted_summary="", search_question="", reason="image_too_large")
    except Exception:
        return VlmQueryResult(ok=False, extracted_summary="", search_question="", reason="invalid_image")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": _VLM_PROMPT},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }
    ]

    try:
        res = await asyncio.wait_for(
            gateway.chat(
                messages=messages,
                role="vlm_hd",
                temperature=0.1,
                max_tokens=800,
                scene="feishu_vlm_query",
            ),
            timeout=timeout_sec,
        )
    except asyncio.TimeoutError:
        logger.warning("Feishu VLM extraction timed out after %.1fs", timeout_sec)
        return VlmQueryResult(ok=False, extracted_summary="", search_question="", reason="timeout")
    except Exception as exc:
        logger.warning("Feishu VLM extraction failed: %s", type(exc).__name__)
        return VlmQueryResult(ok=False, extracted_summary="", search_question="", reason="vlm_error")

    parsed = _parse_json_object(getattr(res, "content", "") or "")
    device_model = _clean_field(parsed.get("device_model"))
    fault_code = _clean_field(parsed.get("fault_code"))
    error_text = _clean_field(parsed.get("error_text"), 240)
    params = _clean_field(parsed.get("params_or_symptom"), 240)
    suggested = _clean_field(parsed.get("suggested_question"), 240)
    glare_note = _clean_field(parsed.get("glare_or_blur_note"), 120)
    readable = _as_bool(parsed.get("readable"), default=True)
    extra_text = _clean_field(user_text, 300)

    if not readable:
        if not extra_text:
            return VlmQueryResult(
                ok=False,
                extracted_summary=glare_note,
                search_question="",
                reason="blurry_or_irrelevant",
            )
        # The picture itself isn't readable, but the user typed a question: search by text only.
        device_model = fault_code = error_text = params = suggested = ""

    has_fields = any([device_model, fault_code, error_text, params, suggested])
    if not has_fields and not extra_text:
        return VlmQueryResult(
            ok=False,
            extracted_summary=glare_note,
            search_question="",
            reason="blurry_or_irrelevant",
        )

    summary_parts: list[str] = []
    if device_model:
        summary_parts.append(f"型号 {device_model}")
    if fault_code:
        summary_parts.append(f"故障码 {fault_code}")
    if error_text:
        summary_parts.append(f"报错 {error_text}")
    if params:
        summary_parts.append(f"现象 {params}")
    if not summary_parts and suggested:
        summary_parts.append(suggested)
    if has_fields:
        if glare_note:
            summary_parts.append(f"注意：{glare_note}")
        extracted_summary = " / ".join(summary_parts)
        if len(extracted_summary) > 240:
            extracted_summary = extracted_summary[:239] + "…"
    else:
        extracted_summary = "图里没认出有效文字，直接按补充的问题查资料"

    question_parts: list[str] = []
    if device_model:
        question_parts.append(f"设备型号：{device_model}")
    if fault_code:
        question_parts.append(f"故障码：{fault_code}")
    if error_text:
        question_parts.append(f"报错信息：{error_text}")
    if params:
        question_parts.append(f"参数/异常现象：{params}")
    if extra_text:
        question_parts.append(f"用户补充：{extra_text}")
    if not question_parts and suggested:
        question_parts.append(suggested)
    search_question = "；".join(question_parts).strip()
    if suggested and extra_text and suggested not in search_question:
        search_question = f"{search_question}；检索问题：{suggested}".strip("；")
    if not search_question:
        search_question = extra_text or suggested

    return VlmQueryResult(
        ok=True,
        extracted_summary=extracted_summary,
        search_question=search_question,
    )
