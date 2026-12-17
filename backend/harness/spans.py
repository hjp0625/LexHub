"""Span 与 token 归因：让"谁花了多少"可查。

用法：
    with span(trace_id, "executor:risk", kind="agent") as sp:
        data = await run(...)          # 内部用 ainvoke_with_usage(chain, inputs, sp)

产出：
  - trace 里追加一条 step_type="span" 的记录（name/duration_ms/tokens/status）；
  - 调用方可以从 SpanRecord 读取 tokens 汇总进报告。
"""
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from harness.trace import trace_manager


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    zh = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    return int(zh * 0.7 + (len(text) - zh) * 0.3) + 1


@dataclass
class SpanRecord:
    name: str
    kind: str = "agent"
    span_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    parent: str = ""
    started: float = field(default_factory=time.time)
    duration_ms: int = 0
    tokens: int = 0
    status: str = "ok"          # ok | error
    error: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "span_id": self.span_id, "name": self.name, "kind": self.kind,
            "parent": self.parent, "duration_ms": self.duration_ms,
            "tokens": self.tokens, "status": self.status, "error": self.error,
            **({"meta": self.meta} if self.meta else {}),
        }


class _Span:
    """with span(...) as sp: ...  —— sp 是 SpanRecord，可直接写 tokens。"""

    def __init__(self, trace_id: str, name: str, kind: str = "agent",
                 parent: str = ""):
        self.trace_id = trace_id
        self.rec = SpanRecord(name=name, kind=kind, parent=parent)

    def __enter__(self) -> SpanRecord:
        return self.rec

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.rec.duration_ms = int((time.time() - self.rec.started) * 1000)
        if exc is not None:
            self.rec.status = "error"
            self.rec.error = f"{type(exc).__name__}: {str(exc)[:80]}"
        try:
            trace_manager.add_step(self.trace_id, "span", self.rec.name, self.rec.to_dict())
        except Exception:
            pass
        return False        # 不吞异常


def span(trace_id: str, name: str, kind: str = "agent", parent: str = "") -> _Span:
    return _Span(trace_id, name, kind, parent)


# ---------------------------------------------------------------- token 归因
try:
    from langchain_core.callbacks import BaseCallbackHandler

    class TokenCounter(BaseCallbackHandler):
        """从 LLM 回调里累计 token；拿不到 usage 时按字符估算。"""

        def __init__(self):
            self.prompt_tokens = 0
            self.completion_tokens = 0
            self.total_tokens = 0

        def on_llm_end(self, response, **kwargs):
            usage = {}
            try:
                usage = (getattr(response, "llm_output", None) or {}).get("token_usage") or {}
            except Exception:
                usage = {}
            if not usage:
                try:
                    msg = response.generations[0][0].message
                    usage = getattr(msg, "usage_metadata", None) or {}
                except Exception:
                    usage = {}
            if usage:
                self.prompt_tokens += usage.get("prompt_tokens") or 0
                self.completion_tokens += usage.get("completion_tokens") or 0
                self.total_tokens += usage.get("total_tokens") or (
                    (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0))
                return
            # 兜底：估算输出字符
            try:
                text = response.generations[0][0].text or ""
                self.total_tokens += _estimate_tokens(text)
            except Exception:
                pass

    HAS_CALLBACK = True
except Exception:  # pragma: no cover
    HAS_CALLBACK = False

    class TokenCounter:  # type: ignore
        def __init__(self):
            self.prompt_tokens = self.completion_tokens = self.total_tokens = 0


async def ainvoke_with_usage(chain, inputs: Dict[str, Any], rec: Optional[SpanRecord] = None):
    """调用 LangChain chain，并把 token 记到 span 上。"""
    counter = TokenCounter()
    try:
        out = await chain.ainvoke(inputs, config={"callbacks": [counter]})
    finally:
        # 部分 OpenAI 兼容端点不返回 usage：按输入+输出字符估算，避免只算输出
        if counter.prompt_tokens == 0:
            est_prompt = sum(_estimate_tokens(str(v)) for v in (inputs or {}).values())
            counter.prompt_tokens = est_prompt
            counter.total_tokens += est_prompt
        if rec is not None:
            rec.tokens += counter.total_tokens
    return out


def summarize(records: List[SpanRecord]) -> Dict[str, Any]:
    """把一组 span 汇总成报告里的 usage 字段。"""
    usage = {}
    total = 0
    for r in records:
        usage[r.name] = {"ms": r.duration_ms, "tokens": r.tokens,
                         "status": r.status, "error": r.error}
        total += r.tokens
    return {"agents": usage, "total_tokens": total}
