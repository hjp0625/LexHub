"""法条检索：**本地库优先，不足再调外部 API**。

为什么这样排：
  1. 本地是 5.5 万条法条的向量库，毫秒级、零成本、不受外部限流影响；
  2. 外部（得理）有网络延迟、配额和凭据问题，只该作为"本地没覆盖到"的补充；
  3. 之前是外部优先、本地兜底，还要处理"外部挂了→本地"和"本地不足→外部"的**双向回退**，
     容易递归、重复检索、来源不清。现在只保留一个方向。

判定"本地不足"的三个条件（任一满足即补外部）：
  - 本地命中数 < LAW_LOCAL_MIN（默认 3）
  - 最高相似度 < LAW_LOCAL_MIN_SCORE（默认 0.45）
  - 本地一条都没有
"""
import os
from typing import Any, Dict, List, Optional

from knowledge import corpus

MIN_LOCAL = int(os.getenv("LAW_LOCAL_MIN", "3"))
MIN_SCORE = float(os.getenv("LAW_LOCAL_MIN_SCORE", "0.45"))


def _item(hit: Dict[str, Any], source: str) -> Dict[str, Any]:
    meta = hit.get("metadata") or {}
    return {
        "law": meta.get("law") or meta.get("source") or "",
        "article_no": meta.get("article_no") or meta.get("article") or "",
        "text": (hit.get("text") or "").strip(),
        "score": round(float(hit.get("score") or 0.0), 3),
        "law_id": str(meta.get("law_id") or meta.get("id") or hit.get("id") or ""),
        "source": source,
    }


def local_hits(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """本地向量检索；带一次 query 改写（口语→法言法语），失败不阻断。"""
    rewritten = query
    try:
        from knowledge import query_rewrite

        rewritten, _terms = query_rewrite.rewrite(query)
    except Exception:
        pass
    try:
        return corpus.query(rewritten, top_k=top_k) or []
    except Exception:
        return []


def need_external(items: List[Dict[str, Any]]) -> bool:
    if not items:
        return True
    if len(items) < MIN_LOCAL:
        return True
    return float(items[0].get("score") or 0) < MIN_SCORE


def _dedupe(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen, out = set(), []
    for it in items:
        key = (it.get("law", ""), it.get("article_no", ""), (it.get("text") or "")[:40])
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out


async def retrieve_law(query: str, top_k: int = 5, allow_external: bool = True) -> Dict[str, Any]:
    """本地优先 → 不足补外部 → 合并去重。返回结构化证据 + 来源。"""
    hits = local_hits(query, top_k)
    local_items = [_item(h, "local") for h in hits]
    external_items: List[Dict[str, Any]] = []
    external_error = ""

    if allow_external and need_external(local_items):
        try:
            from tools.deli_tools import deli_law_search_items

            external_items = await deli_law_search_items(query, top_k)
        except Exception as e:  # noqa: BLE001
            external_error = f"{type(e).__name__}: {str(e)[:80]}"

    merged = _dedupe(local_items + external_items)[:top_k]
    if external_items and local_items:
        source = "local+external"
    elif external_items:
        source = "external"
    elif local_items:
        source = "local"
    else:
        source = "none"
    return {
        "items": merged,
        "meta": {
            "source": source,
            "local": len(local_items),
            "external": len(external_items),
            "external_error": external_error,
            "threshold": {"min_local": MIN_LOCAL, "min_score": MIN_SCORE},
        },
    }


def render(result: Dict[str, Any], max_items: int = 5, item_chars: int = 220) -> str:
    """把结构化结果渲染成给模型看的文本（带来源标记）。"""
    items = (result.get("items") or [])[:max_items]
    if not items:
        return "未找到相关法条。"
    lines = []
    for i, it in enumerate(items, 1):
        tag = f"{it.get('law', '')} {it.get('article_no', '')}".strip()
        src = it.get("source", "")
        text = (it.get("text") or "")[:item_chars]
        lines.append(f"{i}. [{tag}]（{src}，相似度 {it.get('score', 0):.2f}）\n{text}")
    head = ""
    meta = result.get("meta") or {}
    if meta.get("source") == "local+external":
        head = f"[本地 {meta.get('local', 0)} 条 + 外部补充 {meta.get('external', 0)} 条]\n"
    return head + "\n\n".join(lines)
