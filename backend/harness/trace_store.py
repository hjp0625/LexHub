"""Trace 落盘：SQLite 持久化，重启不丢、可按 trace_id 回放。

之前 trace 只在进程内 dict，重启即失；还有 `_init_demo_traces()` 伪造三条演示数据，
演示时会被问穿。现在改为：
  - 每次 start/add_step/end 都写库（写穿）；
  - 查询优先读库，内存只做"进行中"的缓存；
  - 删掉假数据。
"""
import json
import os
import sqlite3
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.getenv("TRACE_DB", os.path.join(DATA_DIR, "trace.db"))

_lock = threading.Lock()
_conn: Optional[sqlite3.Connection] = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    trace_id    TEXT PRIMARY KEY,
    agent_id    TEXT,
    status      TEXT DEFAULT 'running',
    start_ts    REAL,
    end_ts      REAL,
    duration_ms REAL,
    total_tokens INTEGER DEFAULT 0,
    tool_calls  INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_traces_start ON traces(start_ts DESC);

CREATE TABLE IF NOT EXISTS trace_steps (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id  TEXT,
    step_type TEXT,
    content   TEXT,
    metadata  TEXT,
    ts        REAL
);
CREATE INDEX IF NOT EXISTS idx_steps_trace ON trace_steps(trace_id, id);
"""


def get_conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        os.makedirs(DATA_DIR, exist_ok=True)
        _conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.executescript(SCHEMA)
        _conn.commit()
    return _conn


def close():
    global _conn
    if _conn is not None:
        _conn.close()
        _conn = None


def start(trace_id: str, agent_id: str, ts: float):
    with _lock:
        conn = get_conn()
        conn.execute(
            "INSERT INTO traces(trace_id,agent_id,status,start_ts) VALUES (?,?,'running',?) "
            "ON CONFLICT(trace_id) DO UPDATE SET agent_id=?, status='running', start_ts=?",
            (trace_id, agent_id, ts, agent_id, ts),
        )
        conn.commit()


def add_step(trace_id: str, step_type: str, content: str, metadata: Dict[str, Any], ts: float):
    with _lock:
        conn = get_conn()
        cur = conn.execute(
            "INSERT INTO trace_steps(trace_id,step_type,content,metadata,ts) VALUES (?,?,?,?,?)",
            (trace_id, step_type, (content or "")[:2000],
             json.dumps(metadata or {}, ensure_ascii=False), ts),
        )
        conn.commit()
        return cur.lastrowid


def end(trace_id: str, ts: float, duration_ms: float, total_tokens: int, tool_calls: int):
    with _lock:
        conn = get_conn()
        conn.execute(
            "UPDATE traces SET status='done', end_ts=?, duration_ms=?, total_tokens=?, tool_calls=? "
            "WHERE trace_id=?",
            (ts, duration_ms, total_tokens, tool_calls, trace_id),
        )
        conn.commit()


def get(trace_id: str) -> Optional[Dict[str, Any]]:
    conn = get_conn()
    row = conn.execute("SELECT * FROM traces WHERE trace_id=?", (trace_id,)).fetchone()
    if not row:
        return None
    steps = conn.execute(
        "SELECT step_type,content,metadata,ts FROM trace_steps WHERE trace_id=? ORDER BY id",
        (trace_id,),
    ).fetchall()
    return {
        "trace_id": row["trace_id"],
        "agent_id": row["agent_id"],
        "status": row["status"],
        "start_ts": row["start_ts"],
        "end_ts": row["end_ts"],
        "duration_ms": row["duration_ms"] or 0,
        "total_tokens": row["total_tokens"] or 0,
        "tool_calls": row["tool_calls"] or 0,
        "steps": [
            {"step_type": s["step_type"], "content": s["content"],
             "metadata": json.loads(s["metadata"] or "{}"), "ts": s["ts"]}
            for s in steps
        ],
    }


def list_recent(limit: int = 20) -> List[Dict[str, Any]]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM traces ORDER BY start_ts DESC LIMIT ?", (limit,)
    ).fetchall()
    return [{
        "trace_id": r["trace_id"], "agent_id": r["agent_id"], "status": r["status"],
        "start_ts": r["start_ts"], "end_ts": r["end_ts"],
        "duration_ms": r["duration_ms"] or 0, "total_tokens": r["total_tokens"] or 0,
        "tool_calls": r["tool_calls"] or 0,
    } for r in rows]


def stats() -> Dict[str, Any]:
    conn = get_conn()
    row = conn.execute(
        "SELECT COUNT(*) c, AVG(duration_ms) d, SUM(tool_calls) t, SUM(total_tokens) k FROM traces"
    ).fetchone()
    return {"traces": row["c"] or 0, "avg_duration_ms": round(row["d"] or 0, 1),
            "tool_calls": row["t"] or 0, "tokens": row["k"] or 0}


def clear():
    with _lock:
        conn = get_conn()
        conn.execute("DELETE FROM trace_steps")
        conn.execute("DELETE FROM traces")
        conn.commit()


def fmt_ts(ts: Optional[float]) -> str:
    if not ts:
        return ""
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
