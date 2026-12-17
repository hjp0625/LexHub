"""熔断器：某个工具连续失败到阈值后，短时间内直接拒绝调用，避免拖垮整个 loop。

状态机（进程内，按工具名各自独立）：
    CLOSED  正常放行；连续失败 +1
    OPEN    直接拒绝（返回 circuit_open），冷却期后半开放行一次探测
    HALF    探测成功 → 回到 CLOSED；失败 → 继续 OPEN

阈值/窗口/冷却都可用环境变量调整：
    BREAKER_THRESHOLD=3  BREAKER_WINDOW=60  BREAKER_COOLDOWN=30
"""
import os
import threading
import time
from typing import Dict, List


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


class CircuitBreaker:
    def __init__(self, threshold: int = None, window: float = None, cooldown: float = None):
        self.threshold = threshold or int(_env_float("BREAKER_THRESHOLD", 3))
        self.window = window or _env_float("BREAKER_WINDOW", 60.0)
        self.cooldown = cooldown or _env_float("BREAKER_COOLDOWN", 30.0)
        self._lock = threading.Lock()
        self._failures: Dict[str, List[float]] = {}
        self._opened_at: Dict[str, float] = {}
        self._half_open: Dict[str, bool] = {}

    # ------------------------------------------------------------ 查询
    def allow(self, tool: str) -> bool:
        """True 表示放行。OPEN 冷却结束后放行一次（半开探测）。"""
        with self._lock:
            opened = self._opened_at.get(tool)
            if opened is None:
                return True
            if time.time() - opened >= self.cooldown:
                # 冷却结束，放行一次探测
                self._half_open[tool] = True
                self._opened_at.pop(tool, None)
                self._failures.pop(tool, None)
                return True
            return False

    def state(self, tool: str) -> str:
        with self._lock:
            if tool in self._opened_at:
                return "open"
            if self._half_open.get(tool):
                return "half_open"
            return "closed"

    # ------------------------------------------------------------ 记录
    def record_success(self, tool: str):
        with self._lock:
            self._failures.pop(tool, None)
            self._half_open.pop(tool, None)
            self._opened_at.pop(tool, None)

    def record_failure(self, tool: str) -> bool:
        """返回 True 表示本次失败导致熔断打开。"""
        now = time.time()
        with self._lock:
            # 半开状态下的失败：立刻重新打开
            if self._half_open.pop(tool, False):
                self._opened_at[tool] = now
                return True
            lst = [t for t in self._failures.get(tool, []) if now - t <= self.window]
            lst.append(now)
            self._failures[tool] = lst
            if len(lst) >= self.threshold:
                self._opened_at[tool] = now
                self._failures.pop(tool, None)
                return True
            return False

    def failures(self, tool: str) -> int:
        with self._lock:
            now = time.time()
            return len([t for t in self._failures.get(tool, []) if now - t <= self.window])

    def reset(self, tool: str = None):
        with self._lock:
            if tool:
                self._failures.pop(tool, None)
                self._opened_at.pop(tool, None)
                self._half_open.pop(tool, None)
            else:
                self._failures.clear()
                self._opened_at.clear()
                self._half_open.clear()

    def snapshot(self) -> Dict[str, str]:
        with self._lock:
            tools = set(self._failures) | set(self._opened_at) | set(self._half_open)
        return {t: self.state(t) for t in sorted(tools)}


breaker = CircuitBreaker()
