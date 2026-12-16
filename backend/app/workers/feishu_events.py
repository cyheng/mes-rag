"""Feishu WebSocket event extractors, connection probe, callback builders, and task draining."""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any, Callable

from app.core.logging import get_logger
from app.feishu.service import IncomingCardAction, IncomingFeishuMessage

logger = get_logger(__name__)

DRAIN_INFLIGHT_TIMEOUT_SEC = 15.0
DRAIN_CANCEL_GRACE_SEC = 1.0


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _parse_value_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        except Exception as exc:
            logger.debug("Failed to parse Feishu action value JSON: %s", exc)
    return {}


def extract_message_event(data: Any) -> IncomingFeishuMessage:
    event = _get(data, "event")
    header = _get(data, "header")
    message = _get(event, "message")
    sender = _get(event, "sender")
    sender_id = _get(sender, "sender_id")
    open_id = str(_get(sender_id, "open_id") or _get(event, "open_id") or "")
    chat_id = str(_get(message, "chat_id") or _get(event, "chat_id") or "")
    chat_type = str(_get(message, "chat_type") or _get(event, "chat_type") or "")
    msg_type = str(_get(message, "message_type") or _get(message, "msg_type") or "")
    content = _get(message, "content")
    if not isinstance(content, str):
        content = json.dumps(content or {}, ensure_ascii=False)
    return IncomingFeishuMessage(
        event_id=str(_get(header, "event_id") or _get(data, "event_id") or ""),
        message_id=str(_get(message, "message_id") or ""),
        chat_id=chat_id,
        open_id=open_id,
        chat_type=chat_type,
        msg_type=msg_type,
        content=content,
    )


def extract_card_action(data: Any) -> IncomingCardAction:
    event = _get(data, "event")
    header = _get(data, "header")
    operator = _get(event, "operator")
    action = _get(event, "action")
    context = _get(event, "context")
    open_id = str(_get(operator, "open_id") or "")
    chat_id = str(_get(context, "open_chat_id") or _get(event, "open_chat_id") or "")
    card_message_id = str(_get(context, "open_message_id") or _get(event, "open_message_id") or "")
    value = _parse_value_dict(_get(action, "value"))
    return IncomingCardAction(
        open_id=open_id,
        chat_id=chat_id,
        action_value=value,
        card_message_id=card_message_id,
        event_id=str(_get(header, "event_id") or _get(data, "event_id") or ""),
    )


def extract_chat_entered(data: Any) -> tuple[str, str]:
    event = _get(data, "event")
    chat_id = str(_get(event, "chat_id") or "")
    operator_id = _get(event, "operator_id")
    open_id = str(_get(operator_id, "open_id") or _get(event, "open_id") or "")
    return open_id, chat_id


def probe_lark_connection(ws_client: Any) -> tuple[str, str]:
    """Map lark.ws.Client internal connection state to a heartbeat status."""
    if ws_client is None:
        return "error", "websocket client not initialized"
    conn = getattr(ws_client, "_conn", None)
    if conn is None:
        return "reconnecting", "websocket not connected"
    closed_attr = getattr(conn, "closed", None)
    if closed_attr is True:
        return "reconnecting", "websocket closed"
    state_attr = getattr(conn, "state", None)
    if state_attr is not None:
        name = str(getattr(state_attr, "name", state_attr)).upper()
        if name == "CONNECTING":
            return "reconnecting", "websocket connecting"
        if name in ("CLOSED", "CLOSING"):
            return "reconnecting", "websocket closed"
    close_code = getattr(conn, "close_code", None)
    if close_code is not None:
        return "reconnecting", "websocket closed"
    return "connected", ""


def submit_to_worker(
    state: dict[str, Any],
    coro_factory: Callable[[Any], Any],
) -> Any:
    loop = state.get("loop")
    service = state.get("service")
    if loop is None or service is None or not getattr(loop, "is_running", lambda: False)():
        logger.warning("Feishu worker loop/service not ready; event dropped")
        return None
    try:
        coro = coro_factory(service)
        fut = asyncio.run_coroutine_threadsafe(coro, loop)
        lock = state.get("inflight_lock")
        if lock is None:
            lock = threading.Lock()
            state["inflight_lock"] = lock
            state["inflight"] = set()
        inflight = state["inflight"]
        with lock:
            inflight.add(fut)

        def _done(f: Any) -> None:
            with lock:
                inflight.discard(f)
            try:
                if f.cancelled():
                    return
                exc = f.exception()
                if exc is not None:
                    logger.warning("Feishu callback coroutine failed: %s", type(exc).__name__)
            except Exception as exc:
                logger.debug("Feishu callback done hook error: %s", exc)

        fut.add_done_callback(_done)
        return fut
    except Exception as exc:
        logger.warning("Feishu callback submit failed: %s", type(exc).__name__)
        return None


async def _drain_inflight(state: dict[str, Any], timeout_sec: float = DRAIN_INFLIGHT_TIMEOUT_SEC) -> None:
    """Wait for submitted event handlers to finish before closing shared resources."""
    lock = state.get("inflight_lock")
    if lock is None:
        return
    with lock:
        pending = list(state.get("inflight", ()))
    if not pending:
        return
    loop = asyncio.get_running_loop()
    waiters: dict[asyncio.Future[Any], Any] = {}
    for future in pending:
        if isinstance(future, asyncio.Future):
            waiters[asyncio.ensure_future(future, loop=loop)] = future
        else:
            waiters[asyncio.wrap_future(future, loop=loop)] = future
    done, still = await asyncio.wait(waiters.keys(), timeout=timeout_sec)
    for waiter in done:
        try:
            waiter.result()
        except Exception as exc:
            logger.debug("Drained Feishu handler finished with error: %s", exc)
    if still:
        logger.warning(
            "Feishu worker shutdown timed out after %.1fs with %d in-flight event(s); cancelling them",
            timeout_sec,
            len(still),
        )
        for waiter in still:
            try:
                waiters[waiter].cancel()
            except Exception as exc:
                logger.debug("Failed cancelling Feishu waiter: %s", exc)
        try:
            done_after_cancel, _ = await asyncio.wait(still, timeout=DRAIN_CANCEL_GRACE_SEC)
            for waiter in done_after_cancel:
                try:
                    waiter.result()
                except BaseException as exc:
                    logger.debug("Cancelled Feishu handler finalized with %s", type(exc).__name__)
        except Exception as exc:
            logger.debug("Feishu cancel grace wait error: %s", exc)


def make_message_callback(submit: Callable[[Callable[[Any], Any]], Any]) -> Callable[[Any], None]:
    def _callback(data: Any) -> None:
        try:
            msg = extract_message_event(data)
        except Exception as exc:
            logger.warning("Feishu message event parse failed: %s", type(exc).__name__)
            return
        submit(lambda service: service.handle_message_event(msg))

    return _callback


def make_chat_entered_callback(submit: Callable[[Callable[[Any], Any]], Any]) -> Callable[[Any], None]:
    def _callback(data: Any) -> None:
        try:
            open_id, chat_id = extract_chat_entered(data)
        except Exception as exc:
            logger.warning("Feishu chat entered parse failed: %s", type(exc).__name__)
            return
        submit(lambda service: service.handle_p2p_chat_entered(open_id, chat_id))

    return _callback


def _build_card_response() -> Any:
    try:
        from lark_oapi.event.callback.model.p2_card_action_trigger import P2CardActionTriggerResponse

        return P2CardActionTriggerResponse({"toast": {"type": "info", "content": "正在处理"}})
    except Exception:
        return {"toast": {"type": "info", "content": "正在处理"}}


def make_card_action_callback(submit: Callable[[Callable[[Any], Any]], Any]) -> Callable[[Any], Any]:
    def _callback(data: Any) -> Any:
        try:
            action = extract_card_action(data)
        except Exception as exc:
            logger.warning("Feishu card action parse failed: %s", type(exc).__name__)
            return _build_card_response()
        submit(lambda service: service.handle_card_action(action))
        return _build_card_response()

    return _callback
