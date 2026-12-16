"""Standalone Feishu WebSocket long-connection worker.

Dual-thread / dual-event-loop architecture:
- Main thread runs lark.ws.Client.start() (its own loop).
- A daemon thread runs the worker event loop hosting ModelGateway, RAGEngine, Redis,
  DB pool, LarkApiClient and FeishuBotService.

Event/card callbacks only extract args and submit coroutines to the worker loop,
returning immediately (<50ms) to satisfy Feishu's 3-second callback deadline.

Run: python -m app.workers.feishu_worker
When FEISHU_ENABLED=false (default), exits cleanly with code 0 without importing
lark_oapi.ws or connecting to Redis. Misconfiguration (enabled but missing credentials)
and fatal runtime errors exit nonzero so Docker can restart the worker.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import sys
import threading
from typing import Any, Callable

from app.core.config import AppSettings, get_settings
from app.core.logging import get_logger, setup_logging
from app.feishu.status import write_feishu_worker_status
from app.workers.feishu_events import (
    DRAIN_CANCEL_GRACE_SEC,
    DRAIN_INFLIGHT_TIMEOUT_SEC,
    _build_card_response,
    _drain_inflight,
    extract_card_action,
    extract_chat_entered,
    extract_message_event,
    make_card_action_callback,
    make_chat_entered_callback,
    make_message_callback,
    probe_lark_connection,
    submit_to_worker,
)

logger = get_logger(__name__)

HEARTBEAT_INTERVAL_SEC = 10.0
HEARTBEAT_TTL_SEC = 35
READY_WAIT_TIMEOUT_SEC = 60.0
WS_SHUTDOWN_TIMEOUT_SEC = 2.0
WORKER_JOIN_TIMEOUT_SEC = DRAIN_INFLIGHT_TIMEOUT_SEC + DRAIN_CANCEL_GRACE_SEC + 5.0


async def _write_fatal_error_status(redis_client: Any, state: dict[str, Any]) -> None:
    """Best-effort immediate error heartbeat before the worker closes Redis."""
    if redis_client is None or not state.get("fatal_error"):
        return
    try:
        await write_feishu_worker_status(
            redis_client,
            "error",
            detail=str(state.get("fatal_error"))[:120],
            ttl_sec=HEARTBEAT_TTL_SEC,
        )
    except Exception as exc:
        logger.warning("Feishu fatal status write failed: %s", type(exc).__name__)


async def _heartbeat_loop(settings: AppSettings, redis_client: Any, state: dict[str, Any]) -> None:
    while True:
        try:
            if state.get("fatal_error"):
                status, detail = "error", str(state.get("fatal_error"))[:120]
            else:
                status, detail = probe_lark_connection(state.get("ws_client"))
            await write_feishu_worker_status(
                redis_client,
                status,  # type: ignore[arg-type]
                detail=detail,
                ttl_sec=HEARTBEAT_TTL_SEC,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Feishu heartbeat write failed: %s", type(exc).__name__)
        await asyncio.sleep(HEARTBEAT_INTERVAL_SEC)


async def _worker_main(settings: AppSettings, state: dict[str, Any]) -> None:
    import redis.asyncio as aioredis

    from app.core.db import aclose_db_pool, init_db_pool
    from app.feishu.client import LarkApiClient
    from app.feishu.service import FeishuBotService
    from app.feishu.store import FeishuStore
    from app.llm_gateway.model_gateway import ModelGateway
    from app.rag.engine import RAGEngine

    redis_client = aioredis.from_url(settings.redis_url, decode_responses=True)
    gateway = None
    heartbeat_task = None
    stop_event = asyncio.Event()
    state["stop_event"] = stop_event
    state["redis"] = redis_client
    stop_requested = state.get("stop_requested")
    if isinstance(stop_requested, threading.Event) and stop_requested.is_set():
        stop_event.set()
    try:
        try:
            await asyncio.to_thread(init_db_pool, settings.psycopg_dsn)
        except Exception as exc:
            logger.warning("Feishu worker DB pool init deferred: %s", type(exc).__name__)
        gateway = ModelGateway(settings)
        engine = RAGEngine(settings, gateway)
        api_client = LarkApiClient(settings.feishu_app_id, settings.feishu_app_secret)
        store = FeishuStore(settings, redis_client)
        service = FeishuBotService(settings, api_client, store, engine, gateway)
        state["service"] = service
        state["ready"].set()
        if isinstance(stop_requested, threading.Event) and stop_requested.is_set():
            stop_event.set()
        heartbeat_task = asyncio.create_task(_heartbeat_loop(settings, redis_client, state))
        await stop_event.wait()
    except Exception as exc:
        state["fatal_error"] = type(exc).__name__
        logger.warning("Feishu worker loop failed: %s", type(exc).__name__)
        state["ready"].set()
    finally:
        if heartbeat_task is not None:
            heartbeat_task.cancel()
            try:
                await heartbeat_task
            except asyncio.CancelledError:
                logger.debug("Feishu heartbeat task cancelled")
            except Exception as exc:
                logger.debug("Feishu heartbeat task ended with error: %s", exc)
        await _drain_inflight(state, DRAIN_INFLIGHT_TIMEOUT_SEC)
        if state.get("fatal_error"):
            await _write_fatal_error_status(redis_client, state)
        if gateway is not None:
            try:
                await gateway.close()
            except Exception as exc:
                logger.debug("Closing Feishu worker ModelGateway failed: %s", exc)
        try:
            await redis_client.aclose()
        except Exception as exc:
            logger.debug("Closing Feishu worker Redis client failed: %s", exc)
        try:
            await aclose_db_pool()
        except Exception as exc:
            logger.debug("Closing Feishu worker DB pool failed: %s", exc)


def _worker_thread(settings: AppSettings, state: dict[str, Any]) -> None:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    state["loop"] = loop
    try:
        loop.run_until_complete(_worker_main(settings, state))
    finally:
        try:
            loop.run_until_complete(loop.shutdown_asyncgens())
        except Exception as exc:
            logger.debug("Feishu worker asyncgen shutdown failed: %s", exc)
        try:
            loop.close()
        except Exception as exc:
            logger.debug("Feishu worker event loop close failed: %s", exc)


def _stop_worker(state: dict[str, Any]) -> None:
    stop_requested = state.get("stop_requested")
    if isinstance(stop_requested, threading.Event):
        stop_requested.set()
    loop = state.get("loop")
    stop_event = state.get("stop_event")
    if loop is not None and stop_event is not None:
        try:
            loop.call_soon_threadsafe(stop_event.set)
        except Exception as exc:
            logger.debug("Feishu worker stop signal scheduling failed: %s", exc)


async def _write_missing_cred_error(settings: AppSettings) -> None:
    import redis.asyncio as aioredis

    client = None
    try:
        client = aioredis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=1.0,
            socket_timeout=1.0,
        )
        await write_feishu_worker_status(client, "error", "missing feishu credentials")
    except Exception as exc:
        logger.debug("Writing missing Feishu credentials status failed: %s", exc)
    finally:
        if client is not None:
            try:
                await client.aclose()
            except Exception as exc:
                logger.debug("Closing temporary Feishu status Redis client failed: %s", exc)


def _install_signal_handlers(stop_cb: Callable[[], None]) -> None:
    def _handler(_signum: int, _frame: Any) -> None:
        # Stop the background worker loop, then raise KeyboardInterrupt so the main
        # thread escapes lark.ws.Client.start()'s infinite _select() loop and runs
        # the finally block (worker join / cleanup) before the process exits.
        try:
            stop_cb()
        finally:
            raise KeyboardInterrupt

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, _handler)
        except Exception as exc:
            logger.debug("Skipping signal handler registration for %s: %s", sig_name, exc)


def _configure_logging() -> None:
    # Standalone worker needs timestamps and INFO logs on stdout; skip if caller (e.g. pytest)
    # already configured root handlers.
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            stream=sys.stdout,
        )
    # lark_oapi attaches its own StreamHandler to logger "Lark"; disable propagation to avoid duplicate lines.
    logging.getLogger("Lark").propagate = False


def _prepare_ws_runtime() -> tuple[Any, Any, asyncio.AbstractEventLoop, Any]:
    """Create a dedicated main-thread event loop and bind lark_oapi.ws.client.loop to it.

    lark_oapi.__init__ eagerly imports lark_oapi.ws.client, which captures asyncio.get_event_loop()
    into a module global on first import. Importing lark_oapi here on the main thread (before the
    background worker thread starts) and explicitly binding lark_oapi.ws.client.loop guarantees
    ws_client.start() never collides with the already-running worker_loop.
    """
    ws_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(ws_loop)

    import lark_oapi as lark
    import lark_oapi.ws.client as lark_ws_client_mod

    prev_ws_mod_loop = getattr(lark_ws_client_mod, "loop", None)
    lark_ws_client_mod.loop = ws_loop
    return lark, lark_ws_client_mod, ws_loop, prev_ws_mod_loop


def _shutdown_ws_runtime(
    ws_client: Any,
    lark_ws_client_mod: Any,
    ws_loop: asyncio.AbstractEventLoop,
    prev_ws_mod_loop: Any,
) -> None:
    """Cancel leftover SDK tasks, close the websocket cleanly, and close the main-thread loop."""
    try:
        if ws_client is not None and hasattr(ws_client, "_auto_reconnect"):
            ws_client._auto_reconnect = False
        if not ws_loop.is_closed() and not ws_loop.is_running():
            pending = [t for t in asyncio.all_tasks(ws_loop) if not t.done()]
            for task in pending:
                task.cancel()
            if pending:
                try:
                    ws_loop.run_until_complete(
                        asyncio.wait_for(
                            asyncio.gather(*pending, return_exceptions=True),
                            timeout=WS_SHUTDOWN_TIMEOUT_SEC,
                        )
                    )
                except Exception as exc:
                    logger.debug("Feishu WS pending task cleanup timed out or failed: %s", exc)
            if ws_client is not None and getattr(ws_client, "_conn", None) is not None:
                disconnect = getattr(ws_client, "_disconnect", None)
                if callable(disconnect):
                    try:
                        ws_loop.run_until_complete(
                            asyncio.wait_for(disconnect(), timeout=WS_SHUTDOWN_TIMEOUT_SEC)
                        )
                    except Exception as exc:
                        logger.debug("Feishu WS disconnect during shutdown failed: %s", exc)
            try:
                ws_loop.run_until_complete(ws_loop.shutdown_asyncgens())
            except Exception as exc:
                logger.debug("Feishu WS asyncgen shutdown failed: %s", exc)
            ws_loop.close()
    finally:
        if lark_ws_client_mod is not None and prev_ws_mod_loop is not ws_loop:
            try:
                if prev_ws_mod_loop is not None and not prev_ws_mod_loop.is_closed():
                    lark_ws_client_mod.loop = prev_ws_mod_loop
            except Exception as exc:
                logger.debug("Restoring previous lark_oapi WS loop failed: %s", exc)
        try:
            asyncio.set_event_loop(None)
        except Exception as exc:
            logger.debug("Clearing main-thread event loop failed: %s", exc)


def main() -> int:
    setup_logging()
    settings = get_settings()
    if not settings.feishu_enabled:
        logger.info("FEISHU_ENABLED is false, skipping feishu_worker startup.")
        return 0
    if not settings.feishu_app_id or not settings.feishu_app_secret:
        logger.warning("FEISHU_ENABLED=true but credentials missing, skipping startup.")
        try:
            asyncio.run(_write_missing_cred_error(settings))
        except Exception as exc:
            logger.debug("Failed to record missing-cred status: %s", exc)
        return 1

    _configure_logging()
    logger.info("Starting feishu_worker (pid=%d)", os.getpid())

    lark, lark_ws_client_mod, ws_loop, prev_ws_mod_loop = _prepare_ws_runtime()
    ws_client: Any = None
    state: dict[str, Any] = {
        "loop": None,
        "service": None,
        "redis": None,
        "ready": threading.Event(),
        "stop_requested": threading.Event(),
        "ws_client": None,
        "fatal_error": None,
        "inflight": set(),
        "inflight_lock": threading.Lock(),
    }
    worker_thread = threading.Thread(target=_worker_thread, args=(settings, state), daemon=True)
    exit_code = 0
    try:
        worker_thread.start()
        if not state["ready"].wait(timeout=READY_WAIT_TIMEOUT_SEC):
            logger.error("feishu_worker init timed out after %.0fs; exiting.", READY_WAIT_TIMEOUT_SEC)
            _stop_worker(state)
            worker_thread.join(timeout=5.0)
            return 1
        if state.get("fatal_error") and state.get("service") is None:
            logger.error("feishu_worker init failed: %s", state.get("fatal_error"))
            _stop_worker(state)
            worker_thread.join(timeout=5.0)
            return 1

        def _submit(coro_factory: Callable[[Any], Any]) -> Any:
            return submit_to_worker(state, coro_factory)

        event_handler = (
            lark.EventDispatcherHandler.builder("", "")
            .register_p2_im_message_receive_v1(make_message_callback(_submit))
            .register_p2_im_chat_access_event_bot_p2p_chat_entered_v1(make_chat_entered_callback(_submit))
            .register_p2_card_action_trigger(make_card_action_callback(_submit))
            .build()
        )
        ws_client = lark.ws.Client(
            settings.feishu_app_id,
            settings.feishu_app_secret,
            event_handler=event_handler,
            log_level=lark.LogLevel.INFO,
        )
        if hasattr(ws_client, "on_reconnecting"):
            ws_client.on_reconnecting = lambda: logger.warning("Feishu websocket lost connection, reconnecting")
        if hasattr(ws_client, "on_reconnected"):
            ws_client.on_reconnected = lambda: logger.info("Feishu websocket reconnected")
        state["ws_client"] = ws_client

        def _request_stop() -> None:
            _stop_worker(state)

        _install_signal_handlers(_request_stop)
        logger.info("Background worker ready; starting Feishu WebSocket long connection")
        try:
            ws_client.start()
        except KeyboardInterrupt:
            logger.info("Feishu worker received stop signal, shutting down")
            _request_stop()
        except Exception as exc:
            exit_code = 1
            state["fatal_error"] = type(exc).__name__
            logger.warning("feishu_worker websocket stopped with error: %s", type(exc).__name__)
            _request_stop()
        finally:
            _stop_worker(state)
            worker_thread.join(timeout=WORKER_JOIN_TIMEOUT_SEC)
    finally:
        _shutdown_ws_runtime(ws_client, lark_ws_client_mod, ws_loop, prev_ws_mod_loop)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
