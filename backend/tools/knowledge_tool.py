"""本地法律知识库检索（v2）

相比原版的三处关键修复：
  1. 检索走 knowledge/corpus.py 的统一入口，集合是 **cosine** 空间，
     得分 = 1 - distance 才是真正的相似度（原版拿 L2 距离算"相关度"）。
  2. 得理 API 的结果 **upsert 回同一个向量集合**，不再写 index.json
     —— 原版"写 JSON、读 Chroma"导致缓存永远命中不了。
  3. 同步的 embedding 调用放到线程里（asyncio.to_thread），不阻塞事件循环。
"""
import asyncio
import json
import os
from typing import List, Tuple

from langchain_core.tools import tool

from harness.registry import registry
from knowledge import corpus

KNOWLEDGE_DIR = corpus.KNOWLEDGE_DIR
INDEX_FILE = corpus.LEGACY_INDEX


# ---------------------------------------------------------------- 兜底检索
def _search_json_index(query: str, top_k: int = 5) -> str:
    """只在向量库不可用时兜底：字符重叠打分（很不准，仅保证有输出）。"""
    docs = []
    for path in (corpus.LAWS_JSONL, corpus.LEGACY_SAMPLE, corpus.LEGACY_INDEX):
        if not os.path.exists(path):
            continue
        if path.endswith(".jsonl"):
            with open(path, "r", encoding="utf-8") as f:
                docs = [json.loads(l) for l in f if l.strip()]
        else:
            with open(path, "r", encoding="utf-8") as f:
                docs = json.load(f)
        if docs:
            break
    if not docs:
        return "本地知识库尚未构建：请先导入语料并建索引（knowledge/import_laws.py → build_index_v2.py）"

    q = set(query)
    scored = sorted(((sum(1 for c in q if c in d.get("text", "")), d) for d in docs), key=lambda x: -x[0])
    out = []
    for i, (_, d) in enumerate(scored[:top_k], 1):
        m = d.get("metadata", {}) or {}
        tag = f"{m.get('law') or m.get('source', '未知来源')} {m.get('article_no') or m.get('article', '')}".strip()
        out.append(f"{i}. [{tag}]\n{d.get('text', '')[:400]}")
    return "\n\n".join(out)


# ---------------------------------------------------------------- 向量检索
def _search_chroma(query: str, top_k: int = 5, where: dict = None) -> Tuple[str, int]:
    """返回 (格式化文本, 命中条数)。保留此函数名，兼容 diagnose_retrieval.py。"""
    # 先做 query 改写（口语 → 法言法语），失败就用原句，绝不因为改写挂掉检索
    rewritten = query
    try:
        from knowledge import query_rewrite

        rewritten, _terms = query_rewrite.rewrite(query)
    except Exception:
        rewritten = query
    try:
        hits: List[dict] = corpus.query(rewritten, top_k=top_k, where=where)
    except Exception as e:
        return f"{_search_json_index(query, top_k)}\n\n[向量检索失败，已降级：{type(e).__name__}: {e}]", 0
    if not hits:
        return _search_json_index(query, top_k), 0
    return corpus.format_hits(hits), len(hits)


def _cache_deli_result(query: str, deli_text: str) -> int:
    """把得理结果写回**同一个向量集合**（原版写的是 index.json，永远读不到）。"""
    if not deli_text or any(k in deli_text for k in ("不可用", "未找到", "未配置")):
        return 0
    docs = []
    for i, entry in enumerate(deli_text.split("\n\n")):
        entry = entry.strip()
        if len(entry) < 30:
            continue
        clean = entry.replace("<em>", "").replace("</em>", "")
        import hashlib

        cid = "deli_cache_" + hashlib.md5(clean.encode("utf-8")).hexdigest()[:16]
        docs.append(
            {
                "id": cid,
                "text": clean,
                "metadata": {"law": "得理API", "article_no": "", "source": "deli_cache", "query": query},
            }
        )
    try:
        return corpus.upsert_docs(docs)
    except Exception:
        return 0


# ---------------------------------------------------------------- tool
@tool
async def search_knowledge(query: str) -> dict:
    """检索法律知识库（本地优先，不足再补外部）。返回结构化证据条目。"""
    from tools.law_retrieval import retrieve_law

    result = await retrieve_law(query, top_k=5)
    return {"items": result.get("items", []),
            "source": (result.get("meta") or {}).get("source", ""),
            "meta": result.get("meta") or {}}


registry.register(search_knowledge, allowed_agents=["*"])
