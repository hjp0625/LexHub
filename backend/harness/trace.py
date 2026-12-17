"""Trace：内存缓存进行中的链路 + SQLite 落盘（写穿）。

改动：
  - start/add_step/end 写穿到 `harness.trace_store`，重启不丢；
  - 查询优先读库（可回放历史），内存只服务"进行中"的 trace；
  - 删掉 `_init_demo_traces()` 假数据。
"""
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from harness import trace_store


@dataclass
class TraceStep:
    step_type: str  # observe / think / tool_call / tool_result / output / memory / budget
    content: str
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Trace:
    session_id: str
    agent_id: str
    steps: List[TraceStep] = field(default_factory=list)
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    total_tokens: int = 0
    tool_call_count: int = 0

    @property
    def duration_ms(self) -> float:
        end = self.end_time or time.time()
        return (end - self.start_time) * 1000

    def to_dict(self) -> dict:
        return {
            "trace_id": self.session_id,
            "agent_name": self.agent_id,
            "start_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.start_time)),
            "duration_ms": round(self.duration_ms, 1),
            "total_tokens": self.total_tokens,
            "tool_call_count": self.tool_call_count,
            "steps": [
                {
                    "step_type": s.step_type,
                    "tool_name": s.metadata.get("tool_name", ""),
                    "result_preview": s.content[:200] if s.content else "",
                    "duration_ms": s.metadata.get("duration_ms", 0),
                    "timestamp": s.timestamp,
                }
                for s in self.steps
            ],
        }


def _from_store(d: Dict[str, Any]) -> Trace:
    t = Trace(session_id=d["trace_id"], agent_id=d.get("agent_id", ""),
              start_time=d.get("start_ts") or time.time(),
              end_time=d.get("end_ts"))
    t.total_tokens = d.get("total_tokens") or 0
    t.tool_call_count = d.get("tool_calls") or 0
    t.steps = [
        TraceStep(step_type=s["step_type"], content=s.get("content", ""),
                  timestamp=s.get("ts") or 0, metadata=s.get("metadata") or {})
        for s in d.get("steps", [])
    ]
    return t


class TraceManager:
    _instance = None
    _traces: Dict[str, Trace] = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._traces = {}
        return cls._instance

    # ------------------------------------------------------------ 写（写穿）
    def start_trace(self, session_id: str, agent_id: str) -> Trace:
        trace = Trace(session_id=session_id, agent_id=agent_id)
        self._traces[session_id] = trace
        try:
            trace_store.start(session_id, agent_id, trace.start_time)
        except Exception:
            pass
        return trace

    def add_step(self, session_id: str, step_type: str, content, metadata: Dict = None):
        trace = self._traces.get(session_id)
        meta = metadata if isinstance(metadata, dict) else {"detail": metadata}
        if trace:
            step = TraceStep(step_type=step_type, content=str(content or ""), metadata=meta)
            trace.steps.append(step)
            if step_type == "tool_call":
                trace.tool_call_count += 1
        try:
            trace_store.add_step(session_id, step_type, str(content or ""), meta, time.time())
        except Exception:
            pass

    def end_trace(self, session_id: str, total_tokens: int = 0):
        trace = self._traces.get(session_id)
        if not trace:
            return
        trace.end_time = time.time()
        if total_tokens:
            trace.total_tokens = total_tokens
        try:
            trace_store.end(session_id, trace.end_time, trace.duration_ms,
                            trace.total_tokens, trace.tool_call_count)
        except Exception:
            pass

    # ------------------------------------------------------------ 读
    def get_trace(self, session_id: str) -> Optional[Trace]:
        if session_id in self._traces:
            return self._traces[session_id]
        try:
            d = trace_store.get(session_id)
            return _from_store(d) if d else None
        except Exception:
            return None

    def get_recent_traces(self, limit: int = 20) -> List[Trace]:
        try:
            rows = trace_store.list_recent(limit)
            if rows:
                return [_from_store(d) for d in rows]
        except Exception:
            pass
        traces = sorted(self._traces.values(), key=lambda t: t.start_time, reverse=True)
        return traces[:limit]

    def stats(self) -> Dict[str, Any]:
        try:
            return trace_store.stats()
        except Exception:
            return {"traces": 0, "avg_duration_ms": 0, "tool_calls": 0, "tokens": 0}


trace_manager = TraceManager()
