import httpx
import re
import json
import time
import urllib.request
import urllib.error
from typing import Optional, List
from langchain_core.tools import tool

from config import settings
from harness.registry import registry
from harness.tool_errors import (AuthError, NotConfiguredError, UpstreamError,
                                 from_http_status)
from tools.deli_stats import deli_stats


DELI_LAW_URL = "https://openapi.delilegal.com/api/qa/v3/search/queryListLaw"
DELI_LAW_INFO_URL = "https://openapi.delilegal.com/api/qa/v3/search/lawInfo"
DELI_CASE_URL = "https://openapi.delilegal.com/api/qa/v3/search/queryListCase"

# MCP 的 law-list 已返回全文；按 id 缓存，供 get_law_detail 使用
_LAW_CACHE: dict = {}
_LAW_CACHE_MAX = 200


def _check_deli_credentials() -> Optional[str]:
    """新版个人版用 API Key（Bearer）；老版企业版用 appid+secret。"""
    from tools import deli_mcp

    if deli_mcp.available():
        return None
    if settings.DELI_APPID and settings.DELI_SECRET \
            and not settings.DELI_APPID.startswith("your-") \
            and not settings.DELI_SECRET.startswith("your-"):
        return None
    return "得理凭据未配置：请在 .env 设置 DELI_API_KEY（个人版）或 DELI_APPID+DELI_SECRET（企业版）"


def _get_deli_headers() -> dict:
    return {
        "appid": settings.DELI_APPID,
        "secret": settings.DELI_SECRET,
        "Content-Type": "application/json",
    }


def _urllib_post(url: str, headers: dict, body: dict) -> dict:
    """urllib 后备 POST 请求"""
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _urllib_get(url: str, headers: dict, params: dict) -> dict:
    """urllib 后备 GET 请求"""
    query = urllib.parse.urlencode(params)
    full_url = f"{url}?{query}" if query else url
    get_headers = {k: v for k, v in headers.items() if k != "Content-Type"}
    req = urllib.request.Request(full_url, headers=get_headers, method="GET")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


async def _async_post(url: str, headers: dict, body: dict) -> dict:
    """异步 POST，httpx 优先，urllib 后备"""
    try:
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            response = await client.post(url, headers=headers, json=body)
            response.raise_for_status()
            return response.json()
    except Exception:
        import asyncio
        return await asyncio.get_event_loop().run_in_executor(
            None, _urllib_post, url, headers, body
        )


async def _async_get(url: str, headers: dict, params: dict) -> dict:
    """异步 GET，httpx 优先，urllib 后备"""
    try:
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            response = await client.get(url, headers=headers, params=params)
            response.raise_for_status()
            return response.json()
    except Exception:
        import asyncio
        return await asyncio.get_event_loop().run_in_executor(
            None, _urllib_get, url, headers, params
        )


def _cache_key(api_name: str, **kwargs) -> str:
    """生成缓存键"""
    import hashlib
    raw = f"{api_name}:{json.dumps(kwargs, sort_keys=True, ensure_ascii=False)}"
    return hashlib.md5(raw.encode()).hexdigest()



async def _local_fallback(query: str, label: str) -> str:
    """外部法规/案例 API 未配置时，降级到本地 RAG（保证有可用结果，不空转）。"""
    try:
        from tools import knowledge_tool

        fn = knowledge_tool.search_knowledge
        coro = getattr(fn, "coroutine", None)
        text = await coro(query) if coro else fn.func(query)
        return f"[本地库降级·{label}]\n{text}"
    except Exception as e:  # noqa: BLE001
        raise UpstreamError(f"{label}不可用，且本地库检索失败：{type(e).__name__}: {str(e)[:80]}")


class DeliAuthError(AuthError):
    """凭据缺失或失效（继承统一的 AuthError，便于包装层识别）。"""


async def deli_law_search_items(keyword: str, top_k: int = 5) -> list:
    """外部法规检索（MCP law-list），返回结构化条目。"""
    from tools import deli_mcp

    data = await deli_mcp.call_tool("law-list", {
        "query": keyword, "pageNo": 1, "pageSize": top_k,
        "sortField": "correlation", "sortOrder": "desc",
    })
    items = []
    for r in data[:top_k]:
        title = r.get("title") or r.get("name") or ""
        content = (r.get("content") or r.get("lawDetailContent") or "").strip()
        if r.get("id"):
            if len(_LAW_CACHE) >= _LAW_CACHE_MAX:
                _LAW_CACHE.pop(next(iter(_LAW_CACHE)))
            _LAW_CACHE[str(r["id"])] = {"law": title, "text": content[:8000]}
        items.append({
            "law": re.sub(r"[（(]\d{4}[^)）]*[)）]$", "", title).strip() or title,
            "article_no": "",
            "text": content[:1200],
            "score": 0.0,
            "law_id": str(r.get("id") or ""),
            "source": "external",
        })
    return items


@tool
async def search_law(keyword: str) -> str:
    """检索法律法规条文（本地库优先，不足再补外部）。
    仅用于：问法条内容、条号、效力、法律依据。
    不要用于：案例/判例（用 search_case）、寒暄、合同起草（先追问）。
    同一问题不要与 search_case 同时调用。"""
    from tools.law_retrieval import retrieve_law

    result = await retrieve_law(keyword, top_k=5)
    return {"items": result.get("items", []),
            "source": (result.get("meta") or {}).get("source", ""),
            "meta": result.get("meta") or {}}


@tool
async def get_law_detail(law_id: str) -> str:
    """获取法规全文：优先用 law-list 已返回并缓存的全文，其次再查一次。"""
    from tools import deli_mcp

    cached = _LAW_CACHE.get(str(law_id))
    if cached and cached.get("text"):
        return {"items": [{
            "law": cached["law"], "article_no": "", "text": cached["text"],
            "score": 0.0, "law_id": str(law_id), "source": "external",
        }], "source": "external"}

    data = await deli_mcp.call_tool("law-list", {
        "query": law_id, "pageNo": 1, "pageSize": 5,
        "sortField": "correlation", "sortOrder": "desc",
    })
    for r in data:
        if str(r.get("id") or "") == str(law_id) or law_id in str(r.get("title") or ""):
            return {"items": [{
                "law": r.get("title", ""),
                "article_no": "",
                "text": (r.get("content") or "")[:5000],
                "score": 0.0,
                "law_id": str(r.get("id") or law_id),
                "source": "external",
            }], "source": "external"}
    return {"items": [], "source": "external"}


@tool
async def search_case(keyword: str) -> dict:
    """检索相似案例（MCP case-list）。"""
    cred_error = _check_deli_credentials()
    if cred_error:
        raise NotConfiguredError(f"案例库未配置：{cred_error}")

    from tools import deli_mcp

    data = await deli_mcp.call_tool("case-list", {
        "query": keyword, "pageNo": 1, "pageSize": 5,
        "sortField": "correlation", "sortOrder": "desc",
    })
    items = []
    for c in data[:5]:
        case_no = c.get("caseNumber") or c.get("caseNo") or ""
        items.append({
            "law": c.get("title") or "未知案例",
            "article_no": case_no,
            "text": (f"法院: {c.get('court', '')} | 日期: {c.get('judgementDate', '')} | "
                     f"案由: {c.get('cause', '')} | 类型: {c.get('caseType', '')}\n"
                     f"{(c.get('content') or '')[:600]}"),
            "score": 0.0,
            "law_id": str(c.get("id") or ""),
            "source": "external",
        })
    return {"items": items, "source": "external"}


def get_deli_tools():
    return [search_law, get_law_detail, search_case]


# Register all tools with the registry
for _tool in get_deli_tools():
    registry.register(_tool, allowed_agents=["*"])
