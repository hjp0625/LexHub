"""得理开放平台 MCP 客户端（个人版）。

接口：https://platform.delilegal.com/api/v1/mcp
鉴权：Authorization: Bearer <API Key>（控制台「API Keys」创建）
协议：MCP Streamable HTTP（JSON-RPC 2.0，响应可能是 SSE 的 data: 行）

对外只暴露 `call_tool(name, req)`：
    data = await call_tool("case-list", {"query": "...", "pageSize": 5})
    # 返回 MCP 工具 content[0].text 里 JSON 的 data 数组
"""
import asyncio
import json
import os
from typing import Any, Dict, List, Optional

import httpx

from harness.tool_errors import AuthError, RateLimitError, UpstreamError, from_http_status
from tools import deli_cache

DEFAULT_URL = os.getenv("DELI_MCP_URL", "https://platform.delilegal.com/api/v1/mcp")
PROTOCOL = "2024-11-05"

_lock = asyncio.Lock()
_session_id: str = ""
_rpc_id = 0


def _api_key() -> str:
    try:
        from config import settings

        return getattr(settings, "DELI_API_KEY", "") or os.getenv("DELI_API_KEY", "")
    except Exception:
        return os.getenv("DELI_API_KEY", "")


def available() -> bool:
    return bool(_api_key())


def _headers() -> Dict[str, str]:
    h = {
        "Authorization": f"Bearer {_api_key()}",
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if _session_id:
        h["Mcp-Session-Id"] = _session_id
    return h


def _parse(raw: str) -> Optional[dict]:
    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("data:"):
            payload = line[5:].strip()
            if not payload:
                continue
            try:
                return json.loads(payload)
            except Exception:
                continue
    try:
        return json.loads(raw)
    except Exception:
        return None


async def _post(payload: dict, timeout: float = 25.0) -> Optional[dict]:
    global _session_id
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        r = await client.post(DEFAULT_URL, headers=_headers(), json=payload)
        sid = r.headers.get("mcp-session-id") or r.headers.get("Mcp-Session-Id")
        if sid:
            _session_id = sid
        if r.status_code in (401, 403):
            raise AuthError(f"得理 API Key 无效或过期（HTTP {r.status_code}）")
        if r.status_code == 429:
            raise RateLimitError("得理接口限流")
        if r.status_code >= 500:
            raise from_http_status(r.status_code)
        if r.status_code >= 400:
            raise from_http_status(r.status_code, f"得理接口错误（HTTP {r.status_code}）")
        return _parse(r.text)


async def _ensure_session(timeout: float = 20.0):
    global _rpc_id
    if _session_id:
        return
    async with _lock:
        if _session_id:
            return
        _rpc_id += 1
        await _post({
            "jsonrpc": "2.0", "id": _rpc_id, "method": "initialize",
            "params": {"protocolVersion": PROTOCOL, "capabilities": {},
                       "clientInfo": {"name": "lexhub", "version": "1.0"}},
        }, timeout=timeout)
        try:
            await _post({"jsonrpc": "2.0", "method": "notifications/initialized"}, timeout=timeout)
        except Exception:
            pass


async def call_tool(name: str, req: Dict[str, Any], *, timeout: float = 25.0,
                    retry: bool = True) -> List[Dict[str, Any]]:
    """调用 MCP 工具，返回 `data` 数组（工具无 data 时返回 []）。"""
    global _rpc_id, _session_id
    if not available():
        raise AuthError("未配置 DELI_API_KEY")

    cached = deli_cache.get(name, req)
    if cached is not None:
        return cached

    await _ensure_session()
    _rpc_id += 1
    payload = {
        "jsonrpc": "2.0", "id": _rpc_id, "method": "tools/call",
        "params": {"name": name, "arguments": {"req": req}},
    }
    try:
        resp = await _post(payload, timeout=timeout)
    except UpstreamError:
        if not retry:
            raise
        _session_id = ""          # 会话可能过期，重建一次
        await _ensure_session()
        _rpc_id += 1
        payload["id"] = _rpc_id
        resp = await _post(payload, timeout=timeout)

    if not resp:
        raise UpstreamError("得理接口返回空响应")
    if resp.get("error"):
        err = resp["error"]
        msg = str(err.get("message") or err)[:160]
        if "auth" in msg.lower() or "401" in msg:
            raise AuthError(msg)
        raise UpstreamError(f"得理工具错误：{msg}")

    result = resp.get("result") or {}
    if result.get("isError"):
        raise UpstreamError("得理工具返回错误")
    texts = [c.get("text", "") for c in (result.get("content") or []) if c.get("type") == "text"]
    if not texts:
        return []
    try:
        data = json.loads(texts[0])
    except Exception:
        raise UpstreamError("得理返回内容不是 JSON")
    out: list
    if isinstance(data, list):
        out = data
    elif isinstance(data, dict):
        if isinstance(data.get("data"), list):
            out = data["data"]
        elif data.get("taskId"):
            out = [data]
        else:
            out = [data]
    else:
        out = []

    # 空结果不做负缓存（可能只是暂时没命中）
    if out:
        deli_cache.set(name, req, out)
    return out


async def reset_session():
    global _session_id
    _session_id = ""
