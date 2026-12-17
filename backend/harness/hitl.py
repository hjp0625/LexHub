"""HITL：高风险工具执行前需要用户确认（两阶段）。

为什么是"两阶段"而不是"暂停 loop"：
  当前是 LangChain AgentExecutor 的黑盒循环，没有 checkpointer，暂停/恢复很难做对；
  两阶段更简单也更稳：
    1) 工具第一次被调用 → 不执行，登记一条 pending 并返回 `[pending] ... token=...`；
       模型看到后告诉用户"需要确认"；
    2) 用户点确认 → `/api/agent/confirm` 把该条置为 approved；
    3) 下一轮请求里，同一个 (session, tool, args) 命中 approved → 执行一次并标记 consumed。

表：pending_actions(token, session_id, user_id, tool, args, status, created_at, expires_at, decided_at)
状态：pending / approved / rejected / consumed / expired
"""
import contextvars
import json
import os
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.getenv("MEMORY_DB", os.path.join(DATA_DIR, "memory.db"))
TTL = float(os.getenv("HITL_TTL_SECONDS", "600"))

_session_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("hitl_session", default="")

_lock = threading.Lock()
_conn: Optional[sqlite3.Connection] = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS pending_actions (
    token      TEXT PRIMARY KEY,
    session_id TEXT,
    user_id    TEXT,
    tool       TEXT,
    args       TEXT,
    status     TEXT DEFAULT 'pending',
    created_at REAL,
    expires_at REAL,
    decided_at REAL
);
CREATE INDEX IF NOT EXISTS idx_pending_session ON pending_actions(session_id, status);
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


def _args_key(args: Dict[str, Any]) -> str:
    return json.dumps(args or {}, ensure_ascii=False, sort_keys=True, default=str)


def set_session(session_id: str) -> None:
    _session_ctx.set(session_id or "")


def current_session() -> str:
    return _session_ctx.get()


def create(session_id: str, tool: str, args: Dict[str, Any], user_id: str = "") -> Dict[str, Any]:
    """登记待确认动作；同 (session, tool, args) 已有 pending 时复用，避免刷屏。"""
    key = _args_key(args)
    now = time.time()
    with _lock:
        conn = get_conn()
        row = conn.execute(
            "SELECT token,expires_at FROM pending_actions WHERE session_id=? AND tool=? AND args=? "
            "AND status='pending' AND expires_at>?", (session_id, tool, key, now),
        ).fetchone()
        if row:
            return {"token": row["token"], "tool": tool, "args": args,
                    "expires_at": row["expires_at"], "reused": True}
        token = uuid.uuid4().hex[:16]
        conn.execute(
            "INSERT INTO pending_actions(token,session_id,user_id,tool,args,status,created_at,expires_at) "
            "VALUES (?,?,?,?,?,'pending',?,?)",
            (token, session_id, user_id, tool, key, now, now + TTL),
        )
        conn.commit()
    return {"token": token, "tool": tool, "args": args, "expires_at": now + TTL}


def get(token: str) -> Optional[Dict[str, Any]]:
    conn = get_conn()
    row = conn.execute("SELECT * FROM pending_actions WHERE token=?", (token,)).fetchone()
    if not row:
        return None
    d = dict(row)
    d["args"] = json.loads(d.get("args") or "{}")
    return d


def approve(token: str, user_id: str = "") -> Optional[Dict[str, Any]]:
    return _decide(token, "approved", user_id)


def reject(token: str, user_id: str = "") -> Optional[Dict[str, Any]]:
    return _decide(token, "rejected", user_id)


def _decide(token: str, status: str, user_id: str) -> Optional[Dict[str, Any]]:
    with _lock:
        conn = get_conn()
        row = conn.execute("SELECT * FROM pending_actions WHERE token=?", (token,)).fetchone()
        if not row:
            return None
        if row["status"] != "pending":
            d = dict(row)
            d["args"] = json.loads(d.get("args") or "{}")
            d["error"] = f"状态已是 {row['status']}"
            return d
        if row["expires_at"] and row["expires_at"] < time.time():
            conn.execute("UPDATE pending_actions SET status='expired' WHERE token=?", (token,))
            conn.commit()
            return None
        conn.execute("UPDATE pending_actions SET status=?, decided_at=? WHERE token=?",
                     (status, time.time(), token))
        conn.commit()
        d = dict(row)
        d["args"] = json.loads(d.get("args") or "{}")
        d["status"] = status
        return d


def consume_approval(session_id: str, tool: str, args: Dict[str, Any]) -> Optional[str]:
    """如果存在匹配的 approved 记录，标记 consumed 并返回 token。"""
    key = _args_key(args)
    with _lock:
        conn = get_conn()
        row = conn.execute(
            "SELECT token,expires_at FROM pending_actions "
            "WHERE session_id=? AND tool=? AND args=? AND status='approved' "
            "AND expires_at>? ORDER BY created_at LIMIT 1",
            (session_id, tool, key, time.time()),
        ).fetchone()
        if not row:
            return None
        conn.execute("UPDATE pending_actions SET status='consumed', decided_at=? WHERE token=?",
                     (time.time(), row["token"]))
        conn.commit()
        return row["token"]


def list_pending(session_id: str) -> List[Dict[str, Any]]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM pending_actions WHERE session_id=? AND status IN ('pending','approved') "
        "ORDER BY created_at DESC", (session_id,),
    ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["args"] = json.loads(d.get("args") or "{}")
        out.append(d)
    return out


def stats() -> Dict[str, int]:
    conn = get_conn()
    rows = conn.execute("SELECT status, COUNT(*) c FROM pending_actions GROUP BY status").fetchall()
    return {r["status"]: r["c"] for r in rows}
