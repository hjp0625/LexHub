"""Mem0 式记忆的数据模型与表结构。

和之前 `facts`(KV) 的区别：
  1. 记忆是**自由文本 + metadata**（不是固定 key），更像 Mem0 的 `memory` 字段；
  2. 每条记忆有 **hash**（精确去重）和 **向量**（语义检索）；
  3. 所有变更写 `memory_history`（ADD/UPDATE/DELETE 事件 + 新旧值），可审计、可回放。

表：
  memories(id, memory, hash, user_id, agent_id, run_id, metadata, embedding, model, created_at, updated_at)
  memory_history(id, memory_id, event, old_memory, new_memory, actor, created_at)
"""
import hashlib
import json
import os
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.getenv("MEMORY_DB", os.path.join(DATA_DIR, "memory.db"))

_lock = threading.Lock()
_conn: Optional[sqlite3.Connection] = None

DDL = """
CREATE TABLE IF NOT EXISTS memories (
    id         TEXT PRIMARY KEY,
    memory     TEXT NOT NULL,
    hash       TEXT,
    user_id    TEXT,
    agent_id   TEXT,
    run_id     TEXT,
    metadata   TEXT,
    embedding  BLOB,
    model      TEXT,
    created_at TEXT,
    updated_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_mem_user ON memories(user_id, updated_at);
CREATE INDEX IF NOT EXISTS idx_mem_hash ON memories(hash);

CREATE TABLE IF NOT EXISTS memory_history (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id  TEXT,
    event      TEXT,
    old_memory TEXT,
    new_memory TEXT,
    actor      TEXT,
    created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_hist_mem ON memory_history(memory_id);
"""


@dataclass
class MemoryItem:
    """一条记忆（对齐 Mem0 的 MemoryItem）。"""
    id: str
    memory: str
    user_id: str = ""
    agent_id: str = ""
    run_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    model: str = ""
    embedding: Optional[bytes] = None
    created_at: str = ""
    updated_at: str = ""
    score: float = 0.0

    def to_dict(self, with_embedding: bool = False) -> Dict[str, Any]:
        d = {
            "id": self.id, "memory": self.memory, "user_id": self.user_id,
            "agent_id": self.agent_id, "run_id": self.run_id,
            "metadata": self.metadata, "created_at": self.created_at,
            "updated_at": self.updated_at, "score": self.score,
        }
        if with_embedding:
            d["embedding"] = self.embedding
        return d


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def text_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:32]


def new_id() -> str:
    return uuid.uuid4().hex


def get_conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        os.makedirs(DATA_DIR, exist_ok=True)
        _conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.executescript(DDL)
        _conn.commit()
    return _conn


def close():
    global _conn
    if _conn is not None:
        _conn.close()
        _conn = None


def delete_user(user_id: str) -> Dict[str, int]:
    """隐私：清空某用户的全部记忆与历史。"""
    with _lock:
        conn = get_conn()
        ids = [r["id"] for r in conn.execute("SELECT id FROM memories WHERE user_id=?", (user_id,))]
        n_hist = 0
        if ids:
            q = ",".join("?" * len(ids))
            n_hist = conn.execute(f"DELETE FROM memory_history WHERE memory_id IN ({q})", ids).rowcount
        n_mem = conn.execute("DELETE FROM memories WHERE user_id=?", (user_id,)).rowcount
        conn.commit()
    return {"memories": n_mem, "history": n_hist}


def stats() -> Dict[str, int]:
    conn = get_conn()
    return {t: conn.execute(f"SELECT COUNT(*) c FROM {t}").fetchone()["c"]
            for t in ("memories", "memory_history")}


def dumps(obj: Any) -> str:
    return json.dumps(obj or {}, ensure_ascii=False)
