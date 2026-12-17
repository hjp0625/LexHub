"""工作记忆：把"这一轮该给模型看什么"组装出来，并在预算内做压缩。

和"会话记忆"的区别：
  会话记忆 = 存了什么（原文）；
  工作记忆 = 这一轮取多少、怎么压、放哪一段（预算分配 + 滚动摘要 + 槽位）。

预算表（字符数，中文约 0.7 token/字，可调）：
    system 600 | profile 300 | summary 400 | episodes 300 | retrieval 1600 | recent 900 | output 800
"""
import re
from typing import Any, Dict, List, Optional, Tuple

BUDGET = {
    "system": 600,
    "profile": 300,
    "summary": 400,
    "episodes": 300,
    "retrieval": 1600,
    "recent": 900,
    "output": 800,
}

HISTORY_MAX_MESSAGES = 24
HISTORY_MAX_CHARS = 3200
HISTORY_KEEP_RECENT = 4

NUMBER_RE = re.compile(r"\d")
SKIP_PREFIX = "（更早内容已省略）"


def estimate_tokens(text: str) -> int:
    """粗估 token：中文 0.7/字，ASCII 0.3/字符。"""
    if not text:
        return 0
    zh = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    other = len(text) - zh
    return int(zh * 0.7 + other * 0.3) + 1


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 3)] + "..."


def _truncate_tail(text: str, max_chars: int) -> str:
    """保留**最新**的内容（从尾部截），避免"截断到 400 字丢掉较新事实"。"""
    if len(text) <= max_chars:
        return text
    tail = text[-(max_chars - len(SKIP_PREFIX)):]
    # 从句子边界开始，读起来更像摘要
    idx = min((tail.find(p) for p in ("。", "；", "\n") if tail.find(p) >= 0), default=-1)
    if 0 <= idx < len(tail) // 2:
        tail = tail[idx + 1:]
    return SKIP_PREFIX + tail


def _pick_sentences(text: str) -> List[str]:
    parts = re.split(r"[。！？\n；;]", text)
    return [p.strip() for p in parts if p.strip()]


def summarize_messages(messages: List[Dict[str, str]], prev: str = "", max_chars: int = 300) -> str:
    """增量式滚动摘要：只在**新消息**上抽关键句，再与旧摘要合并；超长时丢最旧的。

    关键点（修掉的 bug）：以前每轮都拿"最近 30 条"重新压，已摘要过的消息会被反复压缩；
    现在调用方只传"游标之后的新消息"，这里再做"保留最新"的尾部截断。
    """
    keep: List[str] = []
    for m in messages:
        role = "用户" if m.get("role") == "user" else "模型"
        for s in _pick_sentences(m.get("content", "")):
            if len(s) < 6:
                continue
            if NUMBER_RE.search(s) or any(k in s for k in
                                          ("要求", "金额", "合同", "赔偿", "时间", "地点", "偏好", "争议")):
                keep.append(f"{role}:{s[:60]}")
    # 批量压缩时由字符预算决定保留量，避免先按句数丢掉仍能放入摘要的事实。
    new_part = " ".join(keep)
    merged = (prev + " " + new_part).strip() if prev else new_part
    return _truncate_tail(merged, max_chars)


def compact(messages: List[Dict[str, str]], max_chars: int = None, keep_recent: int = 4,
            prev_summary: str = "", min_messages: int = 0) -> Tuple[List[Dict[str, str]], str, Dict[str, int]]:
    """把历史压到 max_chars 以内：老的进摘要，近的保留原文。"""
    max_chars = max_chars or BUDGET["recent"]
    total = sum(len(m.get("content", "")) for m in messages)
    should = total > max_chars or (min_messages and len(messages) > min_messages)
    if not should or len(messages) <= keep_recent:
        return messages, prev_summary, {"dropped": 0, "kept": len(messages), "chars": total}

    older, recent = messages[:-keep_recent], messages[-keep_recent:]
    summary = summarize_messages(older, prev=prev_summary, max_chars=BUDGET["summary"])
    kept_chars = sum(len(m.get("content", "")) for m in recent)
    return recent, summary, {"dropped": len(older), "kept": len(recent), "chars": kept_chars}


def format_retrieval(hits: List[Dict[str, Any]], max_chars: int = None) -> str:
    max_chars = max_chars or BUDGET["retrieval"]
    lines, used = [], 0
    for i, h in enumerate(hits, 1):
        meta = h.get("metadata") or {}
        tag = f"{meta.get('law', '')} {meta.get('article_no', '')}".strip()
        text = (h.get("text") or "").strip()
        block = f"[{i}] {tag}：{_truncate(text, 220)}"
        if used + len(block) > max_chars:
            break
        lines.append(block)
        used += len(block)
    return "\n".join(lines)


def format_profile(facts: Dict[str, str], max_chars: int = None) -> str:
    max_chars = max_chars or BUDGET["profile"]
    if not facts:
        return ""
    return _truncate("；".join(f"{k}：{v}" for k, v in facts.items()), max_chars)


def format_episodes(episodes: List[Dict[str, Any]], max_chars: int = None) -> str:
    """把召回的情景记忆压成一段（之前 build() 只用了 facts，episodes 被丢掉了）。"""
    max_chars = max_chars or BUDGET["episodes"]
    if not episodes:
        return ""
    parts = []
    for e in episodes[:3]:
        summary = (e.get("summary") or "").strip()
        if summary:
            parts.append(f"- {_truncate(summary, 100)}")
    return _truncate("\n".join(parts), max_chars)


def build_context(
    system_prompt: str,
    recent_messages: List[Dict[str, str]],
    profile_facts: Optional[Dict[str, str]] = None,
    retrieval_hits: Optional[List[Dict[str, Any]]] = None,
    summary: str = "",
    slots: Optional[Dict[str, str]] = None,
    episodes: Optional[List[Dict[str, Any]]] = None,
    compress: bool = True,
    keep_recent: int = 6,
) -> Dict[str, Any]:
    """组装本轮上下文，单独返回摘要和本轮动态参考资料。

    compress=False 用于"调用方已经按游标切好未摘要原文"的场景——
    此时不能再压一次，否则老内容会和已持久化的摘要叠加，同一事实重复出现。
    """
    if compress:
        recent, new_summary, stats = compact(recent_messages, prev_summary=summary)
    else:
        recent = recent_messages[-keep_recent:]
        new_summary = summary
        stats = {"dropped": max(0, len(recent_messages) - len(recent)),
                 "kept": len(recent),
                 "chars": sum(len(m.get("content", "")) for m in recent)}

    blocks = []
    profile_txt = format_profile(profile_facts or {})
    if profile_txt:
        blocks.append(f"【用户档案】{profile_txt}")
    if slots:
        blocks.append(f"【案情要素】{_truncate('；'.join(f'{k}：{v}' for k, v in slots.items()), 200)}")
    episodes_txt = format_episodes(episodes or [])
    if episodes_txt:
        blocks.append(f"【相关经历】\n{episodes_txt}")
    retrieval_txt = format_retrieval(retrieval_hits or [])
    if retrieval_txt:
        blocks.append("【参考法条】\n" + retrieval_txt)

    system_suffix = "\n\n".join(blocks)
    recent_chars = sum(len(m.get("content", "")) for m in recent)
    total_chars = len(system_prompt) + len(new_summary) + len(system_suffix) + recent_chars
    return {
        "chat_history": recent,
        "system_suffix": system_suffix,
        "summary": new_summary,
        "stats": {
            "system_chars": len(system_prompt),
            "suffix_chars": len(system_suffix),
            "recent_chars": recent_chars,
            "total_chars": total_chars,
            "est_tokens": estimate_tokens(system_prompt) + estimate_tokens(system_suffix)
            + estimate_tokens(new_summary)
            + sum(estimate_tokens(m.get("content", "")) for m in recent),
            "compacted": stats,
        },
    }
