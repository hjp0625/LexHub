"""引用收集与核验：把"答案引用了哪些法条、是否核验过"变成结构化数据。

流程：
  工具返回结构化 items（law / article_no / text / source）
    → 服务层自动 citation.record()
    → 回答结束时 citation.collect() 逐条核验
    → 以 SSE 事件 + 文本块的形式附到最终答案
"""
import contextvars
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

_ctx: contextvars.ContextVar[List[Dict[str, Any]]] = contextvars.ContextVar(
    "citations", default=None)


@dataclass
class Citation:
    law: str
    article_no: str
    text: str
    source: str
    tool: str = ""
    verified: Optional[bool] = None
    law_id: str = ""
    score: float = 0.0
    kind: str = "law"          # law | case

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def reset() -> None:
    _ctx.set([])


def record(items: List[Dict[str, Any]], tool: str = "") -> None:
    """记录一批证据（按 law+article 去重）。"""
    current = _ctx.get()
    if current is None:
        current = []
        _ctx.set(current)
    seen = {(c.get("law"), c.get("article_no")) for c in current}
    for it in items or []:
        law = (it.get("law") or "").strip()
        art = (it.get("article_no") or "").strip()
        if not law:
            continue
        key = (law, art)
        if key in seen:
            continue
        seen.add(key)
        kind = "law" if re.match(r"^第[一二三四五六七八九十百千零〇\d]+条", art) else "case"
        current.append({
            "kind": kind,
            "law": law, "article_no": art,
            "text": (it.get("text") or "")[:500],
            "source": it.get("source") or "",
            "law_id": str(it.get("law_id") or ""),
            "score": float(it.get("score") or 0.0),
            "tool": tool,
        })


def raw() -> List[Dict[str, Any]]:
    return list(_ctx.get() or [])


def _norm_law(name: str) -> str:
    return (name or "").replace("中华人民共和国", "").replace(" ", "").strip()


def _law_variants(law: str) -> list:
    base = _norm_law(law)
    if not base:
        return []
    return [law, base, f"中华人民共和国{base}"]


def _lookup(law: str, article_no: str) -> Optional[Dict[str, Any]]:
    """在本地法条库核验：优先按 (law, article_no) 精确 get，向量检索只作兜底。"""
    try:
        from knowledge import corpus
    except Exception:
        return None

    # 1) 精确匹配（Chroma metadata 过滤，不依赖相似度）
    if article_no:
        try:
            coll = corpus.get_collection()
            for variant in _law_variants(law):
                r = coll.get(where={"$and": [{"law": variant}, {"article_no": article_no}]},
                             limit=1)
                if r.get("ids"):
                    return {"id": r["ids"][0], "metadata": (r.get("metadatas") or [{}])[0],
                            "text": (r.get("documents") or [""])[0], "score": 1.0}
        except Exception:
            pass

    # 2) 兜底：法名过滤 + 条号匹配
    for variant in _law_variants(law):
        try:
            hits = corpus.query(f"{variant} {article_no}".strip(), top_k=50,
                                where={"law": variant}) or []
        except Exception:
            hits = []
        for h in hits:
            meta = h.get("metadata") or {}
            h_art = (meta.get("article_no") or meta.get("article") or "").strip()
            h_law = _norm_law(meta.get("law") or meta.get("source") or "")
            if not h_art:
                continue
            if (not article_no) or article_no == h_art or article_no in h_art or h_art in article_no:
                if _norm_law(variant) in h_law or h_law in _norm_law(variant):
                    return h
    return None


def collect(verify: bool = True) -> List[Dict[str, Any]]:
    """返回引用列表，并标注 verified。"""
    cites: List[Citation] = []
    for c in raw():
        cite = Citation(law=c["law"], article_no=c.get("article_no", ""),
                        text=c.get("text", ""), source=c.get("source", ""),
                        tool=c.get("tool", ""), law_id=c.get("law_id", ""),
                        score=float(c.get("score") or 0.0),
                        kind=c.get("kind", "law"))
        if verify and cite.kind == "law":
            hit = _lookup(cite.law, cite.article_no)
            cite.verified = hit is not None
            if hit:
                meta = hit.get("metadata") or {}
                cite.law_id = cite.law_id or str(meta.get("law_id") or meta.get("id") or "")
                cite.source = cite.source or "local"
        cites.append(cite)
    return [c.to_dict() for c in cites]


def render_markdown(cites: List[Dict[str, Any]], max_items: int = 6) -> str:
    """把引用渲染成答案末尾的文本块。"""
    if not cites:
        return ""
    lines = ["", "---", "**参考法条**"]
    for c in cites[:max_items]:
        if c.get("kind") == "case":
            lines.append(f"- 案例：{c['law']}（{c.get('article_no', '')}，来源：{c.get('source') or '未知'}）")
            continue
        tag = f"《{c['law']}》{c.get('article_no', '')}".strip()
        mark = "已核验" if c.get("verified") else "未核验"
        lines.append(f"- {tag}（{mark}，来源：{c.get('source') or '未知'}）")
    return "\n".join(lines)
