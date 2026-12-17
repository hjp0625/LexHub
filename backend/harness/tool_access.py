"""工具访问控制：把白名单从"给模型看的列表"下沉到"执行时校验"。

背景：
  - `registry.get_tools_for_agent()` 只决定**绑定给模型哪些工具**；
  - 业务代码（contract_draft_agent / docgen_agent / workflows）会直接 `tool.ainvoke(...)`，
    完全绕过这一步；
  - 未知 Agent 的兜底还会拿到注册为 `["*"]` 的全部工具。

约定：
  - 执行前由包装层读 `current_agent()`，不在白名单内 → `permission_denied`；
  - 没有 Agent 上下文（脚本、诊断、迁移期）→ 放行但计数，便于发现待迁移的直调；
  - 未知 Agent 在注册表层直接返回空列表（fail-closed）。
"""
import contextlib
import contextvars
from typing import Iterator, Optional

_current: contextvars.ContextVar[str] = contextvars.ContextVar("tool_agent", default="")
_unscoped = {"n": 0}


def set_agent(agent_id: str):
    """设置当前 Agent，返回 token（用于 reset）。"""
    return _current.set(agent_id or "")


def reset(token) -> None:
    _current.reset(token)


def current_agent() -> str:
    return _current.get()


@contextlib.contextmanager
def scope(agent_id: str) -> Iterator[None]:
    token = _current.set(agent_id or "")
    try:
        yield
    finally:
        _current.reset(token)


def note_unscoped() -> None:
    _unscoped["n"] += 1


def unscoped_calls() -> int:
    return _unscoped["n"]


def reset_stats() -> None:
    _unscoped["n"] = 0


def with_agent(agent_id: str):
    """装饰器：让业务函数内的直接调用也带上 Agent 身份。"""
    def deco(fn):
        import functools

        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            token = _current.set(agent_id)
            try:
                return await fn(*args, **kwargs)
            finally:
                _current.reset(token)

        return wrapper
    return deco
