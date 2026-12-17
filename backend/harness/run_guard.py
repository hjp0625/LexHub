"""单次请求的运行守卫：预算（步数/时间/token）+ 循环检测 + 无进展检测。

为什么用 contextvars：Agent 是单例，多个请求并发时共享实例状态会串；
contextvar 在每个请求的 task 里各有一份，天然隔离。

使用：
    guard = RunGuard(max_steps=6, max_seconds=60, max_tokens=20000)
    run_guard.set_guard(guard)
    ... 工具包装层调用 guard.check() / record_call() / record_result()
    guard.snapshot()  # 写 trace
"""
import contextvars
import json
import time
from collections import Counter
from typing import Any, Dict, Optional

_MAX_CALLS_PER_SIGNATURE = 2   # 同一 (工具+参数) 允许出现 2 次，第 3 次判定为循环


class RunGuard:
    def __init__(self, max_steps: int = 6, max_seconds: float = 60.0,
                 max_tokens: int = 20000):
        self.max_steps = max_steps
        self.max_seconds = max_seconds
        self.max_tokens = max_tokens
        self.steps = 0
        self.tokens = 0
        self.started = time.monotonic()
        self.calls: Counter = Counter()
        self.empty_streak = 0
        self.blocked: list = []
        self.block_reason = ""

    # ------------------------------------------------------------ 检查
    def check(self, tool: str, args: Dict[str, Any]) -> str:
        """返回空串表示放行，否则返回阻断原因。"""
        if self.steps >= self.max_steps:
            return self._block("budget_steps", f"步数用尽（{self.max_steps}）")
        if time.monotonic() - self.started > self.max_seconds:
            return self._block("budget_time", f"超时（>{self.max_seconds:.0f}s）")
        if self.tokens >= self.max_tokens:
            return self._block("budget_tokens", f"token 预算用尽（{self.max_tokens}）")
        sig = self.signature(tool, args)
        if self.calls[sig] >= _MAX_CALLS_PER_SIGNATURE:
            return self._block("loop_detected", f"重复调用 {tool} 相同参数")
        if self.empty_streak >= 2:
            return self._block("no_progress", "连续两次工具无结果")
        return ""

    def _block(self, code: str, message: str) -> str:
        self.block_reason = f"{code}: {message}"
        self.blocked.append(self.block_reason)
        return self.block_reason

    @staticmethod
    def signature(tool: str, args: Dict[str, Any]) -> str:
        return f"{tool}|{json.dumps(args, ensure_ascii=False, sort_keys=True, default=str)}"

    # ------------------------------------------------------------ 记录
    def record_call(self, tool: str, args: Dict[str, Any]):
        self.steps += 1
        self.calls[self.signature(tool, args)] += 1

    def record_result(self, ok: bool, empty: bool):
        if ok and not empty:
            self.empty_streak = 0
        elif ok and empty:
            self.empty_streak += 1
        else:
            self.empty_streak = 0       # 失败不算"无进展"，交给重试/降级

    def add_tokens(self, n: int):
        if n and n > 0:
            self.tokens += int(n)

    def exhausted(self) -> bool:
        return bool(self.blocked)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "steps": self.steps,
            "max_steps": self.max_steps,
            "tokens": self.tokens,
            "max_tokens": self.max_tokens,
            "elapsed_s": round(time.monotonic() - self.started, 2),
            "blocked": self.blocked[-3:],
            "empty_streak": self.empty_streak,
        }


_current: contextvars.ContextVar[Optional[RunGuard]] = contextvars.ContextVar(
    "run_guard", default=None)


def set_guard(guard: Optional[RunGuard]) -> None:
    _current.set(guard)


def current() -> Optional[RunGuard]:
    return _current.get()
