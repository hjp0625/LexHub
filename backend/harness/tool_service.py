"""统一的工具执行服务：模型调用、预检索、业务流程都走这里。

为什么需要它：
  - 之前"执行"分散在三处：AgentExecutor 调包装工具、预检索直接 ainvoke、业务代码也直接 ainvoke；
    权限、预算、熔断、重试各走各的，容易漏。
  - 结果只有渲染后的文本，来源/条目/是否为空都丢了，后续引用核验无从下手。

现在的契约：
  工具返回 `{"items": [...], "source": "...", "data": ...}` 或 raise ToolError；
  服务统一产出 `ToolOutcome`（status/items/source/error/meta），
  模型侧再把它渲染成文本，业务侧直接读结构化字段。
"""
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from harness import breaker as breaker_mod
from harness import citation, hitl, permission, run_guard, tool_access, tool_errors, tool_result


# ------------------------------------------------------------------ 结果对象
@dataclass
class ToolOutcome:
    tool: str
    status: str = "ok"                 # ok | empty | error
    items: List[Dict[str, Any]] = field(default_factory=list)
    source: str = ""                   # local | external | local+external | cache
    data: Any = None                   # 非证据型结果（如抽取字段）
    error: Optional[Dict[str, Any]] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status != "error"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool": self.tool, "status": self.status, "items": self.items,
            "source": self.source, "data": self.data, "error": self.error,
            "meta": self.meta,
        }

    def to_text(self, max_items: int = 5, item_chars: int = 220) -> str:
        """给模型看的文本（带来源与状态）。"""
        if self.status == "error":
            err = self.error or {}
            return (f"[error] code={err.get('code', 'unknown')} "
                    f"retryable={str(err.get('retryable', False)).lower()} "
                    f"{err.get('message', '')}")
        if self.status == "empty":
            return "[ok] 未找到相关结果。" if not self.items else self._render_items(max_items, item_chars)
        if self.items:
            return self._render_items(max_items, item_chars)
        if self.data is not None:
            if isinstance(self.data, str):
                text, truncated, raw_len = tool_result.compress(self.data)
                head = "[ok]" + (f" 已压缩（原始 {raw_len} 字）" if truncated else "")
                return f"{head}\n{text}" if text else head
            import json
            return "[ok] " + json.dumps(self.data, ensure_ascii=False)[:800]
        return "[ok]"

    def _render_items(self, max_items: int, item_chars: int) -> str:
        lines = []
        for i, it in enumerate(self.items[:max_items], 1):
            tag = f"{it.get('law', '')} {it.get('article_no', '')}".strip()
            src = it.get("source", self.source)
            score = it.get("score")
            suffix = f"（{src}" + (f"，{score:.2f}" if isinstance(score, (int, float)) and score else "") + "）"
            text = (it.get("text") or "")[:item_chars]
            lines.append(f"{i}. [{tag}]{suffix}\n{text}")
        more = f"\n…（共 {len(self.items)} 条，已展示前 {min(len(self.items), max_items)} 条）" \
            if len(self.items) > max_items else ""
        return "\n\n".join(lines) + more


# ------------------------------------------------------------------ 解析工具返回值
def _from_raw(tool: str, raw: Any) -> ToolOutcome:
    items: List[Dict[str, Any]] = []
    source = ""
    data = None
    if isinstance(raw, dict) and "ok" in raw:              # 旧信封
        if not raw.get("ok"):
            err = raw.get("error") or {}
            return ToolOutcome(tool, "error", error=err, meta=raw.get("meta") or {})
        raw = raw.get("data")
    if isinstance(raw, dict) and ("items" in raw or "source" in raw):
        items = raw.get("items") or []
        source = raw.get("source") or ""
        data = raw.get("data")
    elif isinstance(raw, list):
        items = raw
    elif isinstance(raw, str):
        data = raw.strip()
        if not data:
            return ToolOutcome(tool, "empty", source=source)
    elif raw is None:
        return ToolOutcome(tool, "empty", source=source)
    else:
        data = raw

    if not items and data in (None, "", [], {}):
        return ToolOutcome(tool, "empty", items=[], source=source, data=data)
    return ToolOutcome(tool, "ok", items=items, source=source, data=data)


def _validate(args: Dict[str, Any]) -> str:
    for k, v in args.items():
        if isinstance(v, str) and not v.strip():
            return f"参数 {k} 不能为空"
    return ""


# ------------------------------------------------------------------ 执行
async def invoke(tool_name: str, args: Dict[str, Any], *, agent_id: str = "",
                 session_id: str = "", purpose: str = "agent",
                 max_attempts: int = None, original: Any = None) -> ToolOutcome:
    """统一执行入口：权限 → 守卫 → 熔断 → HITL → 重试 → 结构化结果。

    `original` 用于未注册的临时工具（测试/内部工具）；正常走 registry。
    """
    from harness.registry import registry

    original = original or registry.get_original(tool_name)
    if original is None:
        return ToolOutcome(tool_name, "error",
                           error={"code": "unknown_tool", "message": f"工具 {tool_name} 未注册",
                                  "retryable": False})

    started = time.perf_counter()
    agent = agent_id or tool_access.current_agent()

    # 1) 参数与权限
    bad = _validate(args)
    if bad:
        return ToolOutcome(tool_name, "error",
                           error={"code": "invalid_args", "message": bad, "retryable": True})
    if agent:
        if not permission.is_tool_allowed(agent, tool_name):
            out = ToolOutcome(tool_name, "error",
                              error={"code": "permission_denied",
                                     "message": f"Agent {agent} 无权调用工具 {tool_name}",
                                     "retryable": False})
            return _record(out, purpose)
    else:
        tool_access.note_unscoped()

    # 2) 预算/循环
    guard = run_guard.current()
    if guard:
        blocked = guard.check(tool_name, args)
        if blocked:
            code = blocked.split(":", 1)[0].strip() or "blocked"
            return _record(ToolOutcome(tool_name, "error",
                                       error={"code": code, "message": blocked, "retryable": False}),
                           purpose)

    # 3) 熔断
    if not breaker_mod.breaker.allow(tool_name):
        return _record(ToolOutcome(tool_name, "error",
                                   error={"code": "circuit_open",
                                          "message": f"工具 {tool_name} 暂时熔断",
                                          "retryable": False}), purpose)

    # 4) HITL
    if permission.requires_confirmation(tool_name):
        sid = session_id or hitl.current_session()
        if not (sid and hitl.consume_approval(sid, tool_name, args)):
            action = hitl.create(sid, tool_name, args)
            return _record(ToolOutcome(tool_name, "error",
                                       error={"code": "need_confirm",
                                              "message": f"需要确认：token={action['token']}",
                                              "retryable": False}), purpose)

    if guard:
        guard.record_call(tool_name, args)

    # 5) 执行（含重试）
    attempts = max_attempts or _max_attempts()
    fn = getattr(original, "coroutine", None) or getattr(original, "func", None)
    err: Optional[Dict[str, Any]] = None
    for i in range(attempts):
        try:
            import asyncio

            if getattr(original, "coroutine", None):
                raw = await asyncio.wait_for(fn(**args), timeout=_timeout())
            else:
                raw = await asyncio.to_thread(fn, **args)
            out = _from_raw(tool_name, raw)
            out.meta.update({"attempts": i + 1, "purpose": purpose, "agent": agent})
            break
        except asyncio.TimeoutError:
            err = {"code": "timeout", "message": f"工具超时（{_timeout():g}s）", "retryable": True}
            out = ToolOutcome(tool_name, "error", error=err)
        except tool_errors.ToolError as e:
            err = {"code": e.code, "message": e.message, "retryable": e.retryable}
            out = ToolOutcome(tool_name, "error", error=err)
        except Exception as e:  # noqa: BLE001
            err = {"code": "exception", "message": f"{type(e).__name__}: {str(e)[:120]}",
                   "retryable": False}
            out = ToolOutcome(tool_name, "error", error=err)

        retryable = bool((out.error or {}).get("retryable"))
        if not retryable or i == attempts - 1:
            out.meta.update({"attempts": i + 1, "purpose": purpose, "agent": agent})
            break
        import asyncio as _a

        await _a.sleep(0.2 * (i + 1))

    out.meta["elapsed_ms"] = int((time.perf_counter() - started) * 1000)

    # 6) 收尾：守卫、熔断、引用
    if out.ok:
        breaker_mod.breaker.record_success(tool_name)
    elif (out.error or {}).get("code") in ("timeout", "upstream", "exception"):
        breaker_mod.breaker.record_failure(tool_name)
    if guard:
        guard.record_result(out.ok, out.status == "empty")
    if out.items:
        citation.record(out.items, tool_name)
    return _record(out, purpose)


def _record(out: ToolOutcome, purpose: str) -> ToolOutcome:
    try:
        tool_result._recent.append({
            "tool": out.tool, "ok": out.ok,
            "code": (out.error or {}).get("code"),
            "status": out.status, "purpose": purpose,
            "elapsed_ms": out.meta.get("elapsed_ms", 0),
        })
    except Exception:
        pass
    return out


def invoke_sync(tool_name: str, args: Dict[str, Any], **kwargs) -> ToolOutcome:
    import asyncio

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop and loop.is_running():
        raise RuntimeError("在事件循环内请使用 await invoke(...)")
    return asyncio.run(invoke(tool_name, args, **kwargs))


def _timeout() -> float:
    import os
    try:
        return float(os.getenv("TOOL_TIMEOUT", "20"))
    except ValueError:
        return 20.0


def _max_attempts() -> int:
    import os
    try:
        return 1 + max(0, int(os.getenv("TOOL_MAX_RETRIES", "2")))
    except ValueError:
        return 3
