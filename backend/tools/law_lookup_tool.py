import asyncio
from langchain_core.tools import tool
from harness.registry import registry
from harness.tool_errors import NotConfiguredError, UpstreamError
from tools.law_parser import parse_law_references, extract_article_numbers


@tool
async def lookup_law_references(text: str) -> dict:
    """从**用户提供的文本**中提取法律引用并查找原文。
    仅用于：用户贴了一段文本，要求"看看引用了哪些法律/核对引用/提取法条"。
    不要用于：回答某条法律讲什么（用 search_law）、检索案例（用 search_case）。
    """
    from harness import tool_service

    refs = parse_law_references(text)
    if not refs:
        return {"items": [], "source": "local", "data": {"refs": []}}

    items = []
    for ref in refs[:5]:
        out = await tool_service.invoke("search_law", {"keyword": ref},
                                        purpose="lookup", max_attempts=1)
        if out.status == "ok" and out.items:
            first = out.items[0]
            items.append({
                "law": ref,
                "article_no": first.get("article_no", ""),
                "text": (first.get("text") or "")[:600],
                "score": 0.0,
                "law_id": str(first.get("law_id") or ""),
                "source": first.get("source", "local"),
            })
    return {"items": items, "source": "local", "data": {"refs": refs}}


registry.register(lookup_law_references, allowed_agents=["*"])
