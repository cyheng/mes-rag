"""Feishu OpenAPI client wrapper (Protocol for tests + lazy lark-oapi implementation)."""

from __future__ import annotations

import asyncio
import io
import json
from typing import Any, Protocol, runtime_checkable

from app.core.logging import get_logger

logger = get_logger(__name__)

SEND_TIMEOUT_SEC = 10.0
PATCH_TIMEOUT_SEC = 10.0
UPLOAD_TIMEOUT_SEC = 30.0
DOWNLOAD_TIMEOUT_SEC = 15.0
# Underlying socket timeout passed to requests via lark.Client so timed-out threads don't hang forever.
HTTP_TIMEOUT_SEC = 30.0

_IM_V1_CACHE: dict[str, Any] | None = None


def _load_im_v1() -> dict[str, Any]:
    """Load request builder classes once, separately from network timeouts."""
    global _IM_V1_CACHE
    if _IM_V1_CACHE is None:
        from lark_oapi.api.im.v1 import (
            CreateImageRequest,
            CreateImageRequestBody,
            CreateMessageRequest,
            CreateMessageRequestBody,
            GetMessageResourceRequest,
            PatchMessageRequest,
            PatchMessageRequestBody,
        )

        _IM_V1_CACHE = {
            "CreateImageRequest": CreateImageRequest,
            "CreateImageRequestBody": CreateImageRequestBody,
            "CreateMessageRequest": CreateMessageRequest,
            "CreateMessageRequestBody": CreateMessageRequestBody,
            "GetMessageResourceRequest": GetMessageResourceRequest,
            "PatchMessageRequest": PatchMessageRequest,
            "PatchMessageRequestBody": PatchMessageRequestBody,
        }
    return _IM_V1_CACHE


@runtime_checkable
class FeishuApiClient(Protocol):
    async def send_card(self, chat_id: str, card: dict[str, Any]) -> str: ...
    async def patch_card(self, message_id: str, card: dict[str, Any]) -> bool: ...
    async def send_text(self, chat_id: str, text: str) -> str: ...
    async def send_image(self, chat_id: str, image_key: str) -> str: ...
    async def upload_image(self, image_bytes: bytes, file_name: str = "highlight.png") -> str: ...
    async def download_message_image(
        self,
        message_id: str,
        image_key: str,
        *,
        max_bytes: int = 10_485_760,
        timeout_sec: float = 15.0,
    ) -> bytes: ...


class LarkApiClient:
    """lark-oapi backed implementation. Imports lark_oapi lazily inside __init__."""

    def __init__(self, app_id: str, app_secret: str) -> None:
        # Lazy import: FEISHU_ENABLED=false never imports lark_oapi at all.
        import lark_oapi as lark

        self._lark = lark
        self._client = (
            lark.Client.builder()
            .app_id(app_id)
            .app_secret(app_secret)
            .timeout(HTTP_TIMEOUT_SEC)
            .log_level(lark.LogLevel.WARNING)
            .build()
        )

    @staticmethod
    def _check_response(resp: Any, action: str) -> None:
        success = getattr(resp, "success", None)
        if callable(success) and success():
            return
        code = getattr(resp, "code", None)
        msg = getattr(resp, "msg", None)
        raise RuntimeError(f"Feishu API {action} failed: code={code} msg={msg}")

    def _create_message_sync(self, chat_id: str, msg_type: str, content: dict[str, Any]) -> str:
        models = _load_im_v1()
        CreateMessageRequest = models["CreateMessageRequest"]
        CreateMessageRequestBody = models["CreateMessageRequestBody"]

        req = (
            CreateMessageRequest.builder()
            .receive_id_type("chat_id")
            .request_body(
                CreateMessageRequestBody.builder()
                .receive_id(chat_id)
                .msg_type(msg_type)
                .content(json.dumps(content, ensure_ascii=False))
                .build()
            )
            .build()
        )
        resp = self._client.im.v1.message.create(req)
        self._check_response(resp, "message.create")
        return str(resp.data.message_id)

    async def send_card(self, chat_id: str, card: dict[str, Any]) -> str:
        await asyncio.to_thread(_load_im_v1)
        return await asyncio.wait_for(
            asyncio.to_thread(self._create_message_sync, chat_id, "interactive", card),
            timeout=SEND_TIMEOUT_SEC,
        )

    async def send_text(self, chat_id: str, text: str) -> str:
        await asyncio.to_thread(_load_im_v1)
        return await asyncio.wait_for(
            asyncio.to_thread(self._create_message_sync, chat_id, "text", {"text": text}),
            timeout=SEND_TIMEOUT_SEC,
        )

    async def send_image(self, chat_id: str, image_key: str) -> str:
        await asyncio.to_thread(_load_im_v1)
        return await asyncio.wait_for(
            asyncio.to_thread(self._create_message_sync, chat_id, "image", {"image_key": image_key}),
            timeout=SEND_TIMEOUT_SEC,
        )

    def _patch_card_sync(self, message_id: str, card: dict[str, Any]) -> bool:
        models = _load_im_v1()
        PatchMessageRequest = models["PatchMessageRequest"]
        PatchMessageRequestBody = models["PatchMessageRequestBody"]

        req = (
            PatchMessageRequest.builder()
            .message_id(message_id)
            .request_body(
                PatchMessageRequestBody.builder()
                .content(json.dumps(card, ensure_ascii=False))
                .build()
            )
            .build()
        )
        try:
            resp = self._client.im.v1.message.patch(req)
        except Exception as exc:
            logger.warning("Feishu patch_card network/rate-limit error: %s", type(exc).__name__)
            return False
        success = getattr(resp, "success", None)
        if callable(success) and success():
            return True
        logger.warning(
            "Feishu patch_card failed: code=%s msg=%s",
            getattr(resp, "code", None),
            str(getattr(resp, "msg", ""))[:200],
        )
        return False

    async def patch_card(self, message_id: str, card: dict[str, Any]) -> bool:
        try:
            await asyncio.to_thread(_load_im_v1)
            return await asyncio.wait_for(
                asyncio.to_thread(self._patch_card_sync, message_id, card),
                timeout=PATCH_TIMEOUT_SEC,
            )
        except TimeoutError:
            logger.warning("Feishu patch_card timed out after %.1fs", PATCH_TIMEOUT_SEC)
            return False
        except Exception as exc:
            logger.warning("Feishu patch_card error: %s", type(exc).__name__)
            return False

    def _upload_image_sync(self, image_bytes: bytes, file_name: str) -> str:
        models = _load_im_v1()
        CreateImageRequest = models["CreateImageRequest"]
        CreateImageRequestBody = models["CreateImageRequestBody"]

        buf = io.BytesIO(image_bytes)
        # lark-oapi's multipart encoder reads the stream's .name as the upload filename.
        buf.name = file_name
        req = (
            CreateImageRequest.builder()
            .request_body(
                CreateImageRequestBody.builder()
                .image_type("message")
                .image(buf)
                .build()
            )
            .build()
        )
        resp = self._client.im.v1.image.create(req)
        self._check_response(resp, "image.create")
        return str(resp.data.image_key)

    async def upload_image(self, image_bytes: bytes, file_name: str = "highlight.png") -> str:
        try:
            await asyncio.to_thread(_load_im_v1)
            return await asyncio.wait_for(
                asyncio.to_thread(self._upload_image_sync, image_bytes, file_name),
                timeout=UPLOAD_TIMEOUT_SEC,
            )
        except TimeoutError:
            logger.warning("Feishu upload_image timed out after %.1fs", UPLOAD_TIMEOUT_SEC)
            raise

    def _download_message_image_sync(self, message_id: str, image_key: str, max_bytes: int) -> bytes:
        models = _load_im_v1()
        GetMessageResourceRequest = models["GetMessageResourceRequest"]

        req = (
            GetMessageResourceRequest.builder()
            .message_id(message_id)
            .file_key(image_key)
            .type("image")
            .build()
        )
        resp = self._client.im.v1.message_resource.get(req)
        self._check_response(resp, "message_resource.get")
        raw_file = getattr(resp, "file", None)
        if raw_file is None:
            data = b""
        elif isinstance(raw_file, (bytes, bytearray)):
            data = bytes(raw_file)
        elif hasattr(raw_file, "read"):
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = raw_file.read(64 * 1024)
                if not chunk:
                    break
                if isinstance(chunk, str):
                    chunk = chunk.encode("utf-8")
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError("Feishu image exceeds maximum allowed bytes")
                chunks.append(chunk)
            data = b"".join(chunks)
        else:
            raise RuntimeError("Feishu message_resource.get returned unexpected stream")
        if len(data) > max_bytes:
            raise ValueError("Feishu image exceeds maximum allowed bytes")
        return data

    async def download_message_image(
        self,
        message_id: str,
        image_key: str,
        *,
        max_bytes: int = 10_485_760,
        timeout_sec: float = DOWNLOAD_TIMEOUT_SEC,
    ) -> bytes:
        await asyncio.to_thread(_load_im_v1)
        return await asyncio.wait_for(
            asyncio.to_thread(self._download_message_image_sync, message_id, image_key, max_bytes),
            timeout=timeout_sec,
        )
