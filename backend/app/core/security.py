"""Admin auth, model-URL SSRF / API-key guards, and sliding-window rate limiting."""

from __future__ import annotations

import hmac
import ipaddress
import re
import socket
import threading
import time
from collections import deque
from urllib.parse import urlparse

from fastapi import HTTPException, Request

from app.core.config import AppSettings, get_settings

_RE_MODEL_API_KEY_ENV = re.compile(r"^[A-Z][A-Z0-9_]{1,48}_API_KEY$")
_FORBIDDEN_ENV_NAMES = {"ADMIN_API_KEY"}
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}
_METADATA_HOSTS = {
    "metadata.google.internal",
    "metadata.goog",
    "169.254.169.254",
    "169.254.170.2",
    "fd00:ec2::254",
}
_PRIVATE_HOST_SUFFIXES = (".local", ".internal", ".localhost")


def get_client_ip(request: Request) -> str:
    """Best-effort client identifier for loopback checks and rate limiting."""
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _extract_token(request: Request) -> str:
    token = request.headers.get("X-Admin-Token", "").strip()
    if token:
        return token
    auth = request.headers.get("Authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def require_admin(request: Request) -> None:
    """Protect management/write routes.

    - 配置了 ADMIN_API_KEY 时：所有请求都必须带上匹配的 X-Admin-Token 或 Authorization: Bearer。
    - 未配置 ADMIN_API_KEY 时：只放行本机回环访问，拒绝来自局域网/公网的请求。
    """
    settings = get_settings()
    expected = settings.admin_api_key
    if expected:
        provided = _extract_token(request)
        if not provided or not hmac.compare_digest(provided, expected):
            raise HTTPException(
                status_code=401,
                detail="需要管理员令牌（请在请求头传入 X-Admin-Token 或 Authorization: Bearer）",
            )
        return

    client_ip = get_client_ip(request).lower()
    if client_ip not in _LOOPBACK_HOSTS:
        raise HTTPException(
            status_code=403,
            detail="未配置 ADMIN_API_KEY，禁止从非本机地址访问管理接口",
        )


def validate_api_key_env_name(env_name: str) -> str:
    """只允许 *_API_KEY 命名的模型密钥环境变量，且禁止读取/改写 ADMIN_API_KEY。"""
    clean = (env_name or "").strip()
    if not clean or clean in _FORBIDDEN_ENV_NAMES or not _RE_MODEL_API_KEY_ENV.match(clean):
        raise HTTPException(
            status_code=400,
            detail="api_key_env 必须以 _API_KEY 结尾（且不能为 ADMIN_API_KEY）",
        )
    return clean


def validate_env_value(val: str) -> str:
    """阻止换行符与空字节写入 .env 造成环境变量注入。"""
    if any(ch in val for ch in ("\r", "\n", "\x00")):
        raise HTTPException(status_code=400, detail="密钥值不能包含换行符或控制字符")
    return val.strip()


def normalize_origin(url: str) -> tuple[str, str, int]:
    """提取 (scheme, lower_host, port) 用于比较接口地址是否换了目标主机。"""
    parsed = urlparse((url or "").strip())
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port or (443 if scheme == "https" else 80)
    return scheme, host, port


def _check_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address, allow_private: bool) -> None:
    if ip_obj.is_link_local or ip_obj.is_unspecified or ip_obj.is_multicast:
        raise HTTPException(status_code=400, detail="接口地址指向不允许的网段（链路本地/未指定/组播）")
    if str(ip_obj) in _METADATA_HOSTS:
        raise HTTPException(status_code=400, detail="接口地址指向云元数据服务，已拦截")
    if not allow_private and (ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_reserved):
        raise HTTPException(
            status_code=400,
            detail="当前模式不允许连接内网或本机地址（如需连接本地 Ollama/vLLM，请设置 ALLOW_PRIVATE_MODEL_URLS=true）",
        )


def validate_model_base_url(url: str, *, allow_private: bool = False, resolve_dns: bool = True) -> str:
    """校验模型 base_url，拦截非 http(s) 协议、云元数据地址以及未授权的内网 SSRF。"""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https"):
        raise HTTPException(status_code=400, detail="接口地址必须使用 http 或 https 协议")
    if parsed.username or parsed.password:
        raise HTTPException(status_code=400, detail="接口地址中不允许嵌入用户名或密码")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise HTTPException(status_code=400, detail="接口地址缺少合法主机名")
    if host in _METADATA_HOSTS:
        raise HTTPException(status_code=400, detail="接口地址指向云元数据服务，已拦截")

    # Literal IP check
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        _check_ip(ip_obj, allow_private)
        return cleaned

    if not allow_private and (
        host in ("localhost", "host.docker.internal") or host.endswith(_PRIVATE_HOST_SUFFIXES)
    ):
        raise HTTPException(
            status_code=400,
            detail="当前模式不允许连接内网或本机地址（如需连接本地 Ollama/vLLM，请设置 ALLOW_PRIVATE_MODEL_URLS=true）",
        )

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
        except OSError:
            # DNS 暂时解析失败时留给后续请求报连接错误，不误报 SSRF
            return cleaned
        for info in infos:
            addr = info[4][0]
            try:
                _check_ip(ipaddress.ip_address(addr), allow_private)
            except ValueError:
                continue

    return cleaned


def is_origin_allowed_for_stored_key(target_url: str, env_name: str, settings: AppSettings) -> bool:
    """只有当目标主机与当前配置里已使用该 env_name 的某个角色一致时，才允许复用服务端保存的密钥。"""
    target_origin = normalize_origin(target_url)
    for role in ("llm_chat", "llm_fast", "vlm_triage", "vlm_hd", "embedding", "rerank"):
        cfg = getattr(settings.models, role, None)
        if cfg is None:
            continue
        if cfg.api_key_env == env_name and normalize_origin(cfg.base_url) == target_origin:
            return True
    return False


class SlidingWindowRateLimiter:
    """线程安全的内存滑动窗口限流器（按 bucket + client_ip 计数）。"""

    def __init__(self, window_sec: float = 60.0) -> None:
        self.window_sec = window_sec
        self._lock = threading.Lock()
        self._hits: dict[tuple[str, str], deque[float]] = {}

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

    def check(self, bucket: str, key: str, limit: int) -> tuple[bool, int]:
        if limit <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - self.window_sec
        k = (bucket, key)
        with self._lock:
            dq = self._hits.get(k)
            if dq is None:
                dq = deque()
                self._hits[k] = dq
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, int(self.window_sec - (now - dq[0])) + 1)
                return False, retry_after
            dq.append(now)
            # 防止长时间运行后 key 无限累积
            if len(self._hits) > 4096:
                stale = [hk for hk, hdq in self._hits.items() if not hdq or hdq[-1] <= cutoff]
                for hk in stale:
                    self._hits.pop(hk, None)
            return True, 0


rate_limiter = SlidingWindowRateLimiter(window_sec=60.0)


def rate_limit_chat(request: Request) -> None:
    settings = get_settings()
    ok, retry_after = rate_limiter.check("chat", get_client_ip(request), settings.rate_limit_chat_per_min)
    if not ok:
        raise HTTPException(
            status_code=429,
            detail="问答请求过于频繁，请稍后再试",
            headers={"Retry-After": str(retry_after)},
        )


def rate_limit_studio(request: Request) -> None:
    settings = get_settings()
    ok, retry_after = rate_limiter.check("studio", get_client_ip(request), settings.rate_limit_studio_per_min)
    if not ok:
        raise HTTPException(
            status_code=429,
            detail="生成请求过于频繁，请稍后再试",
            headers={"Retry-After": str(retry_after)},
        )
