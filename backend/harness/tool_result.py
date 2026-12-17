"""工具结果的统一封装：结构化信封 + 压缩 + 可观测。

为什么要这层：
  1. 原来工具返回纯字符串，"服务暂时不可用"这种自然语言当错误码，
     调用方只能靠 `"不可用" in text` 判断（脆弱）；
  2. 检索结果整段塞进 agent_scratchpad，长结果会把上下文挤爆；
  3. 工具是一次外部调用，耗时/成败/截断都应该被记录下来，才能做失败归因。

对模型暴露的仍是**文本**（省 token），但文本带状态标记，可被程序解析：
    [ok] 共 3 条
    [1] 《劳动合同法》第八十七条：…
    [error] code=timeout retryable=true 工具 search_law 超时（20s）
"""
import json
import os
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

MAX_CHARS = int(os.getenv("TOOL_RESULT_MAX_CHARS", "800"))
MAX_ITEMS = int(os.getenv("TOOL_RESULT_MAX_ITEMS", "3"))
ITEM_CHARS = int(os.getenv("TOOL_RESULT_ITEM_CHARS", "200"))

_recent: deque = deque(maxlen=200)


# ------------------------------------------------------------------ 信封
def ok(data: Any = None, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {"ok": True, "data": data, "error": None, "meta": meta or {}}


def fail(code: str, message: str, retryable: bool = False,
         meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {"ok": False, "data": None,
            "error": {"code": code, "message": message, "retryable": retryable},
            "meta": meta or {}}


def normalize(raw: Any) -> Dict[str, Any]:
    """把工具的原始返回值统一成信封。

    **不做关键词猜测**：工具成功返回的文本就是成功（哪怕写着"未找到"），
    失败必须由工具 raise ToolError 或显式返回 fail() 信封。
    """
    if isinstance(raw, dict) and "ok" in raw:
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return ok("", {"empty": True})
        return ok(text)
    if isinstance(raw, (list, tuple)):
        return ok(list(raw))
    if isinstance(raw, dict):
        return ok(raw)
    return ok(str(raw))


# ------------------------------------------------------------------ 压缩
def _blocks(text: str) -> List[str]:
    parts = [p.strip() for p in text.split("\n\n") if p.strip()]
    return parts or [text]


def compress(data: Any) -> Tuple[str, bool, int]:
    """返回 (给模型看的文本, 是否截断, 原始长度)。

    列表型结果按"条"压：最多 3 条、每条 200 字；
    文本型按"块"压：最多 3 块；仍然超长再按字符截断。
    """
    if isinstance(data, (list, tuple)):
        items = []
        for i, it in enumerate(data[:MAX_ITEMS], 1):
            s = it if isinstance(it, str) else json.dumps(it, ensure_ascii=False)
            items.append(f"[{i}] {s[:ITEM_CHARS]}")
        text = "\n".join(items)
        raw_len = sum(len(str(it)) for it in data)
        more = f"\n…（共 {len(data)} 条，已保留前 {min(len(data), MAX_ITEMS)} 条）" if len(data) > MAX_ITEMS else ""
        return text + more, len(data) > MAX_ITEMS or len(text) > MAX_CHARS, raw_len

    raw = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    raw_len = len(raw)
    blocks = _blocks(raw)
    if len(blocks) > MAX_ITEMS:
        kept = blocks[:MAX_ITEMS]
        text = "\n\n".join(b[:ITEM_CHARS] for b in kept)
        text += f"\n…（共 {len(blocks)} 段，已保留前 {MAX_ITEMS} 段）"
        return text, True, raw_len

    text = raw
    truncated = False
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS] + f"\n…（已截断，原始 {raw_len} 字）"
        truncated = True
    return text, truncated, raw_len


def render(envelope: Dict[str, Any], tool: str = "", elapsed_ms: int = 0) -> str:
    """把信封渲染成模型可读、程序可解析的文本。"""
    if envelope.get("ok"):
        text, truncated, raw_len = compress(envelope.get("data"))
        head = "[ok]"
        if truncated:
            head += f" 已压缩（原始 {raw_len} 字）"
        body = f"{head}\n{text}" if text else head
    else:
        err = envelope.get("error") or {}
        body = (f"[error] code={err.get('code', 'unknown')} "
                f"retryable={str(err.get('retryable', False)).lower()} "
                f"{err.get('message', '')}")
    if tool:
        _recent.append({
            "tool": tool, "ok": bool(envelope.get("ok")),
            "code": (envelope.get("error") or {}).get("code"),
            "elapsed_ms": elapsed_ms,
        })
    return body


def recent_calls(n: int = 20) -> List[Dict[str, Any]]:
    """最近 n 次工具调用的成败/耗时（调试与失败归因用）。"""
    return list(_recent)[-n:]


def stats() -> Dict[str, Any]:
    total = len(_recent)
    if not total:
        return {"total": 0}
    failed = sum(1 for r in _recent if not r["ok"])
    return {
        "total": total,
        "failed": failed,
        "fail_rate": round(failed / total, 3),
        "avg_ms": round(sum(r["elapsed_ms"] for r in _recent) / total, 1),
    }
