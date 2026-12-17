"""向量存储：SQLite + 余弦（Mem0 里 vector_store 的等价物）。

为什么不用 Chroma 存记忆：记忆量级是"每用户几十~几百条"，暴力余弦足够快（<5ms），
而 Chroma 是给 5 万条法条用的。**用错量级的存储是过度设计。**

接口对齐 Mem0：insert / search / update / delete / get / list。
"""
import json
from typing import Any, Dict, List, Optional

import numpy as np

from memory import schema
from memory.schema import MemoryItem


def _cos(a: bytes, b: bytes) -> float:
    va = np.frombuffer(a, dtype="float32")
    vb = np.frombuffer(b, dtype="float32")
    denom = (float(np.linalg.norm(va)) * float(np.linalg.norm(vb))) or 1e-9
    return float(va @ vb / denom)


def _overlap(q: str, t: str) -> float:
    a, b = set(q.replace(" ", "")), set(t.replace(" ", ""))
    return len(a & b) / (len(a) or 1)


def _row_to_item(row) -> MemoryItem:
    return MemoryItem(
        id=row["id"], memory=row["memory"], user_id=row["user_id"] or "",
        agent_id=row["agent_id"] or "", run_id=row["run_id"] or "",
        metadata=json.loads(row["metadata"] or "{}"),
        model=row["model"] or "", embedding=row["embedding"],
        created_at=row["created_at"] or "", updated_at=row["updated_at"] or "",
    )


class VectorStore:
    def insert(self, item: MemoryItem) -> MemoryItem:
        with schema._lock:
            conn = schema.get_conn()
            conn.execute(
                "INSERT INTO memories(id,memory,hash,user_id,agent_id,run_id,metadata,embedding,model,"
                "created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (item.id, item.memory, schema.text_hash(item.memory), item.user_id, item.agent_id,
                 item.run_id, schema.dumps(item.metadata), item.embedding, item.model,
                 item.created_at or schema.now(), item.updated_at or schema.now()),
            )
            conn.commit()
        return item

    def update(self, item: MemoryItem) -> MemoryItem:
        with schema._lock:
            conn = schema.get_conn()
            conn.execute(
                "UPDATE memories SET memory=?, hash=?, metadata=?, embedding=?, model=?, updated_at=? "
                "WHERE id=?",
                (item.memory, schema.text_hash(item.memory), schema.dumps(item.metadata),
                 item.embedding, item.model, schema.now(), item.id),
            )
            conn.commit()
        item.updated_at = schema.now()
        return item

    def delete(self, memory_id: str) -> bool:
        with schema._lock:
            conn = schema.get_conn()
            n = conn.execute("DELETE FROM memories WHERE id=?", (memory_id,)).rowcount
            conn.commit()
        return n > 0

    def get(self, memory_id: str) -> Optional[MemoryItem]:
        row = schema.get_conn().execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
        return _row_to_item(row) if row else None

    def list(self, user_id: str = None, agent_id: str = None, run_id: str = None,
             limit: int = 500) -> List[MemoryItem]:
        sql, args = "SELECT * FROM memories WHERE 1=1", []
        if user_id:
            sql += " AND user_id=?"
            args.append(user_id)
        if agent_id:
            sql += " AND agent_id=?"
            args.append(agent_id)
        if run_id:
            sql += " AND run_id=?"
            args.append(run_id)
        sql += " ORDER BY updated_at DESC LIMIT ?"
        args.append(limit)
        return [_row_to_item(r) for r in schema.get_conn().execute(sql, args)]

    def find_duplicate(self, user_id: str, text: str) -> Optional[MemoryItem]:
        """精确去重（Mem0 的 hash 机制）。"""
        row = schema.get_conn().execute(
            "SELECT * FROM memories WHERE user_id=? AND hash=?", (user_id, schema.text_hash(text))
        ).fetchone()
        return _row_to_item(row) if row else None

    def search(self, user_id: str, query: str, query_embedding: Optional[bytes],
               limit: int = 5, metadata_filter: Dict[str, Any] = None) -> List[MemoryItem]:
        """向量优先、关键词兜底；metadata 过滤先做（缩小候选）。"""
        items = self.list(user_id=user_id, limit=1000)
        if metadata_filter:
            items = [i for i in items
                     if all(i.metadata.get(k) == v for k, v in metadata_filter.items())]
        if not items:
            return []

        scored = []
        for it in items:
            if query_embedding and it.embedding:
                s = _cos(query_embedding, it.embedding)
            else:
                s = _overlap(query, it.memory)
            it.score = s
            scored.append(it)
        scored.sort(key=lambda x: -x.score)
        return scored[:limit]


store = VectorStore()
