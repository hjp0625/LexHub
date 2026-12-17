"""检索结果缓存（SQLite，进程/重启共享）。

为什么不用进程内 dict：
  - 重启即失；多 worker 不共享；评测时同一 query 反复打外部 API 既慢又费积分。

设计：
  - key = sha256(tool + 规范化参数)
  - value = JSON（工具返回的 data 数组）
  - TTL 按工具：法规 24h、案例 6h（可用环境变量覆盖）
  - 超过 200KB 的结果不缓存（法规全文很大，避免把库撑爆）
"""
import hashlib
import json
import os
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.getenv("RETRIEVAL_CACHE_DB", os.path.join(DATA_DIR, "cache.db"))

DEFAULT_TTL = {
    "law-list": int(os.getenv("DELI_CACHE_TTL_LAW", "86400")),
    "case-list": int(os.getenv("DELI_CACHE_TTL_CASE", "21600")),
}
MAX_VALUE_BYTES = int(os.getenv("DELI_CACHE_MAX_BYTES", "200000"))
ENABLED = os.getenv("RETRIEVAL_CACHE", "1") == "1"

_lock = threading.Lock()
_conn: Optional[sqlite3.Connection] = None
_stats = {"hits": 0, "misses": 0, "sets": 0, "skipped_big": 0}

SCHEMA = """
CREATE TABLE IF NOT EXISTS cache (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    expires_at REAL NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cache_exp ON cache(expires_at);
"""


def _get_conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        os.makedirs(DATA_DIR, exist_ok=True)
        _conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.executescript(SCHEMA)
        _conn.commit()
    return _conn


def make_key(tool: str, req: Dict[str, Any]) -> str:
    raw = tool + ":" + json.dumps(req or {}, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def get(tool: str, req: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    if not ENABLED:
        return None
    key = make_key(tool, req)
    now = time.time()
    with _lock:
        conn = _get_conn()
        row = conn.execute("SELECT value, expires_at FROM cache WHERE key=?", (key,)).fetchone()
        if not row:
            _stats["misses"] += 1
            return None
        if row["expires_at"] < now:
            conn.execute("DELETE FROM cache WHERE key=?", (key,))
            conn.commit()
            _stats["misses"] += 1
            return None
        _stats["hits"] += 1
    try:
        data = json.loads(row["value"])
    except Exception:
        return None
    return data if isinstance(data, list) else None


def set(tool: str, req: Dict[str, Any], data: Any, ttl: int = None) -> bool:
    if not ENABLED or not data:      # 不做负缓存（空结果可能是暂时未命中）
        return False
    try:
        payload = json.dumps(data, ensure_ascii=False)
    except Exception:
        return False
    if len(payload.encode("utf-8")) > MAX_VALUE_BYTES:
        _stats["skipped_big"] += 1
        return False
    ttl = ttl if ttl is not None else DEFAULT_TTL.get(tool, 3600)
    now = time.time()
    key = make_key(tool, req)
    with _lock:
        conn = _get_conn()
        conn.execute(
            "INSERT INTO cache(key,value,expires_at,created_at) VALUES (?,?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=?, expires_at=?, created_at=?",
            (key, payload, now + ttl, now, payload, now + ttl, now),
        )
        conn.commit()
        _stats["sets"] += 1
    return True


def purge_expired() -> int:
    with _lock:
        conn = _get_conn()
        n = conn.execute("DELETE FROM cache WHERE expires_at < ?", (time.time(),)).rowcount
        conn.commit()
    return n


def stats() -> Dict[str, int]:
    with _lock:
        conn = _get_conn()
        count = conn.execute("SELECT COUNT(*) c FROM cache").fetchone()["c"]
    return {**_stats, "entries": count}


def reset_stats() -> None:
    for k in ("hits", "misses", "sets", "skipped_big"):
        _stats[k] = 0


def clear() -> int:
    with _lock:
        conn = _get_conn()
        n = conn.execute("DELETE FROM cache").rowcount
        conn.commit()
    return n
