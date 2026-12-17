"""记忆存储层：SQLite（默认，零依赖），可平移到 MySQL。

为什么不用原来的 MySQL：项目默认没有数据库（.env 里 DB_* 全注释），
用 SQLite 可以开箱即用；表结构刻意保持通用，迁 MySQL 只改连接层。

三张核心表：
  facts      长期记忆的"事实"（用户画像/偏好/案情要素），按 (user_id,key) 唯一
  episodes   长期记忆的"情景"（一次任务/一次咨询的摘要）
  messages   会话原文（工作记忆的原料）
  summaries  会话的滚动摘要（工作记忆的压缩产物）
"""
import json
import os
import sqlite3
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.getenv("MEMORY_DB", os.path.join(DATA_DIR, "memory.db"))

_lock = threading.Lock()
_conn: Optional[sqlite3.Connection] = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    user_id   TEXT NOT NULL,
    key       TEXT NOT NULL,
    value     TEXT NOT NULL,
    kind      TEXT DEFAULT 'fact',
    version   INTEGER DEFAULT 1,
    model     TEXT,
    embedding BLOB,
    created_at TEXT,
    updated_at TEXT,
    PRIMARY KEY (user_id, key)
);
CREATE TABLE IF NOT EXISTS fact_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT, key TEXT, value TEXT, version INTEGER, replaced_at TEXT
);
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT, session_id TEXT, summary TEXT, meta TEXT,
    model TEXT, embedding BLOB, created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_episodes_user ON episodes(user_id, created_at);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT, role TEXT, content TEXT, created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    owner      TEXT NOT NULL,
    created_at TEXT,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS summaries (
    session_id TEXT PRIMARY KEY,
    summary TEXT,
    last_message_id INTEGER DEFAULT 0,
    updated_at TEXT
);
"""


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def get_conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        os.makedirs(DATA_DIR, exist_ok=True)
        _conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.executescript(SCHEMA)
        # 幂等迁移：老库没有 last_message_id 列
        cols = [r["name"] for r in _conn.execute("PRAGMA table_info(summaries)")]
        if "last_message_id" not in cols:
            _conn.execute("ALTER TABLE summaries ADD COLUMN last_message_id INTEGER DEFAULT 0")
        _conn.commit()
    return _conn


def close():
    global _conn
    if _conn is not None:
        _conn.close()
        _conn = None


# ------------------------------------------------------------------ facts
def upsert_fact(user_id: str, key: str, value: str, kind: str = "fact",
                model: str = None, embedding: bytes = None) -> Dict[str, Any]:
    """写入/覆盖事实。冲突时旧值进 fact_history，version+1。"""
    with _lock:
        conn = get_conn()
        row = conn.execute(
            "SELECT value, version FROM facts WHERE user_id=? AND key=?", (user_id, key)
        ).fetchone()
        ts = now()
        if row:
            conn.execute(
                "INSERT INTO fact_history(user_id,key,value,version,replaced_at) VALUES (?,?,?,?,?)",
                (user_id, key, row["value"], row["version"], ts),
            )
            conn.execute(
                "UPDATE facts SET value=?, kind=?, model=?, embedding=?, version=?, updated_at=? "
                "WHERE user_id=? AND key=?",
                (value, kind, model, embedding, row["version"] + 1, ts, user_id, key),
            )
            action, version = "updated", row["version"] + 1
        else:
            conn.execute(
                "INSERT INTO facts(user_id,key,value,kind,model,embedding,created_at,updated_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (user_id, key, value, kind, model, embedding, ts, ts),
            )
            action, version = "created", 1
        conn.commit()
    return {"action": action, "key": key, "value": value, "version": version}


def list_facts(user_id: str) -> List[Dict[str, Any]]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT key,value,kind,model,embedding,version,updated_at FROM facts WHERE user_id=? "
        "ORDER BY updated_at DESC", (user_id,)
    ).fetchall()
    return [dict(r) for r in rows]


def delete_user(user_id: str) -> Dict[str, int]:
    """隐私要求：用户删除时级联清掉事实/历史/情景/会话摘要。"""
    with _lock:
        conn = get_conn()
        n = {}
        for table in ("facts", "fact_history", "episodes"):
            cur = conn.execute(f"DELETE FROM {table} WHERE user_id=?", (user_id,))
            n[table] = cur.rowcount
        conn.commit()
    return n


# ------------------------------------------------------------------ episodes
def add_episode(user_id: str, session_id: str, summary: str, meta: Dict[str, Any] = None,
                model: str = None, embedding: bytes = None) -> int:
    with _lock:
        conn = get_conn()
        cur = conn.execute(
            "INSERT INTO episodes(user_id,session_id,summary,meta,model,embedding,created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            (user_id, session_id, summary, json.dumps(meta or {}, ensure_ascii=False),
             model, embedding, now()),
        )
        conn.commit()
        return cur.lastrowid


def list_episodes(user_id: str, limit: int = 200) -> List[Dict[str, Any]]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT id,session_id,summary,meta,model,embedding,created_at FROM episodes "
        "WHERE user_id=? ORDER BY id DESC LIMIT ?", (user_id, limit)
    ).fetchall()
    return [dict(r) for r in rows]


# ------------------------------------------------------------------ messages / summary
def add_message(session_id: str, role: str, content: str):
    with _lock:
        conn = get_conn()
        conn.execute(
            "INSERT INTO messages(session_id,role,content,created_at) VALUES (?,?,?,?)",
            (session_id, role, content, now()),
        )
        conn.commit()


def get_messages(session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT id,role,content FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?",
        (session_id, limit),
    ).fetchall()
    return [{"id": r["id"], "role": r["role"], "content": r["content"]} for r in reversed(rows)]


def get_messages_after(session_id: str, after_id: int, limit: int = 200) -> List[Dict[str, Any]]:
    """只取"还没被摘要过"的消息（游标之后）。"""
    conn = get_conn()
    rows = conn.execute(
        "SELECT id,role,content FROM messages WHERE session_id=? AND id>? ORDER BY id LIMIT ?",
        (session_id, after_id, limit),
    ).fetchall()
    return [{"id": r["id"], "role": r["role"], "content": r["content"]} for r in rows]


def clear_session(session_id: str) -> Dict[str, int]:
    """清空某会话的原文与摘要（不影响长期记忆），连同归属登记一起删。"""
    with _lock:
        conn = get_conn()
        n_msg = conn.execute("DELETE FROM messages WHERE session_id=?", (session_id,)).rowcount
        n_sum = conn.execute("DELETE FROM summaries WHERE session_id=?", (session_id,)).rowcount
        conn.execute("DELETE FROM sessions WHERE session_id=?", (session_id,))
        conn.commit()
    return {"messages": n_msg, "summaries": n_sum}


def set_summary(session_id: str, summary: str, last_message_id: int = None):
    """写摘要；同时推进"已摘要到哪条"的游标。"""
    with _lock:
        conn = get_conn()
        row = conn.execute(
            "SELECT last_message_id FROM summaries WHERE session_id=?", (session_id,)
        ).fetchone()
        cursor = last_message_id if last_message_id is not None else (
            row["last_message_id"] if row else 0)
        conn.execute(
            "INSERT INTO summaries(session_id,summary,last_message_id,updated_at) VALUES (?,?,?,?) "
            "ON CONFLICT(session_id) DO UPDATE SET summary=?, last_message_id=?, updated_at=?",
            (session_id, summary, cursor, now(), summary, cursor, now()),
        )
        conn.commit()


def get_summary(session_id: str) -> str:
    conn = get_conn()
    row = conn.execute("SELECT summary FROM summaries WHERE session_id=?", (session_id,)).fetchone()
    return row["summary"] if row else ""


def get_summary_state(session_id: str):
    """返回 (summary, last_message_id)。"""
    conn = get_conn()
    row = conn.execute(
        "SELECT summary,last_message_id FROM summaries WHERE session_id=?", (session_id,)
    ).fetchone()
    return (row["summary"] or "", row["last_message_id"] or 0) if row else ("", 0)


class SessionOwnershipError(Exception):
    """会话属于其他用户（或登录/匿名身份与创建者不一致）。"""


def bind_session(session_id: str, owner: str) -> str:
    """首次使用某会话时登记归属；已存在则校验。

    owner 取值：
      - 登录用户：JWT 的 sub（邮箱）
      - 匿名用户："anon:<session_id>"
    返回 "created" / "exists"。
    """
    with _lock:
        conn = get_conn()
        row = conn.execute(
            "SELECT owner FROM sessions WHERE session_id=?", (session_id,)
        ).fetchone()
        ts = now()
        if row:
            if row["owner"] != owner:
                raise SessionOwnershipError(
                    f"会话 {session_id[:8]}… 属于其他用户")
            conn.execute("UPDATE sessions SET updated_at=? WHERE session_id=?", (ts, session_id))
            conn.commit()
            return "exists"
        conn.execute(
            "INSERT INTO sessions(session_id,owner,created_at,updated_at) VALUES (?,?,?,?)",
            (session_id, owner, ts, ts),
        )
        conn.commit()
        return "created"


def session_owner(session_id: str) -> str:
    conn = get_conn()
    row = conn.execute("SELECT owner FROM sessions WHERE session_id=?", (session_id,)).fetchone()
    return row["owner"] if row else ""


def stats() -> Dict[str, int]:
    conn = get_conn()
    out = {}
    for t in ("facts", "fact_history", "episodes", "messages", "summaries", "sessions"):
        out[t] = conn.execute(f"SELECT COUNT(*) c FROM {t}").fetchone()["c"]
    return out
