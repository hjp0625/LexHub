"""MemoryManager：Mem0 式门面。

对外接口（对齐 Mem0）：
    add(messages, user_id, agent_id, run_id)  → 抽取 + 决策 + 落库 + 写历史
    search(query, user_id, limit)             → 向量检索
    get_all(user_id) / update(id, text) / delete(id) / history(id)
    forget(user_id)                           → 隐私级联删除

设计要点：
  - 记忆是"自由文本 + metadata"，不是固定 KV；
  - 每次变更都写 memory_history（ADD/UPDATE/DELETE + 新旧值）；
  - embedding 不可用时自动退化为关键词，不让功能崩。
"""
import os
from typing import Any, Dict, List, Optional

from memory import decision, extractor, schema, vector_store
from memory.schema import MemoryItem

EMBED_ENABLED = os.getenv("MEMORY_EMBED", "1") == "1"


class MemoryManager:
    def __init__(self, store=None):
        self.store = store or vector_store.store

    # ---------------------------------------------------------------- 向量
    def _embed(self, texts: List[str]):
        if not EMBED_ENABLED or not texts:
            return None, ""
        try:
            from knowledge import corpus

            vecs = corpus.encode(texts, batch_size=len(texts))
            import numpy as np

            return [np.asarray(v, dtype="float32").tobytes() for v in vecs], corpus.embedding_config()["model"]
        except Exception:
            return None, ""

    # ---------------------------------------------------------------- 写
    def add(self, messages, user_id: str, agent_id: str = "", run_id: str = "",
            metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """messages 可以是 str，或 [{"role","content"}] 列表（只用 user 内容做抽取）。"""
        if isinstance(messages, str):
            users = [messages]
        else:
            users = [m.get("content", "") for m in messages if m.get("role") == "user"]
        text = " ".join(users).strip()
        if not text:
            return {"results": []}

        results: List[Dict[str, Any]] = []

        # 1) 删除意图：先处理（"忘掉我住在杭州的事"）
        if extractor.is_delete_intent(text):
            keys = set(extractor.delete_targets(text))
            vecs_d, _ = self._embed([text])
            hits = self.store.search(user_id, text, vecs_d[0] if vecs_d else None, limit=20)
            deleted = []
            for h in hits:
                same_key = (h.metadata or {}).get("key") in keys if keys else False
                if same_key or h.score >= 0.35:
                    self._log(h.id, "DELETE", h.memory, None)
                    self.store.delete(h.id)
                    deleted.append({"event": "DELETE", "id": h.id, "memory": h.memory,
                                    "score": round(h.score, 3)})
            if deleted:
                return {"results": deleted}

        # 2) 抽取候选
        candidates = extractor.extract(text, kind=(metadata or {}).get("kind", "fact"))
        if not candidates:
            return {"results": []}
        return self.add_candidates(candidates, user_id, agent_id=agent_id, run_id=run_id,
                                   metadata=metadata, negated=extractor.is_negation(text))

    def add_candidates(self, candidates, user_id: str, agent_id: str = "", run_id: str = "",
                       metadata: Dict[str, Any] = None, negated: bool = False) -> Dict[str, Any]:
        """直接写入候选（candidates = [{"memory","metadata"}]），跳过抽取。"""
        results: List[Dict[str, Any]] = []
        vecs, model = self._embed([c["memory"] for c in candidates])

        for i, cand in enumerate(candidates):
            emb = vecs[i] if vecs else None
            similar = self.store.search(user_id, cand["memory"], emb, limit=5)
            exact = self.store.find_duplicate(user_id, cand["memory"])
            d = decision.decide(cand, similar, exact_dup=exact, negated=negated)

            if d["event"] == "ADD":
                item = MemoryItem(
                    id=schema.new_id(), memory=cand["memory"], user_id=user_id,
                    agent_id=agent_id, run_id=run_id,
                    metadata={**(cand.get("metadata") or {}), **(metadata or {})},
                    model=model, embedding=emb,
                    created_at=schema.now(), updated_at=schema.now(),
                )
                self.store.insert(item)
                self._log(item.id, "ADD", None, item.memory)
                results.append({"event": "ADD", "id": item.id, "memory": item.memory,
                                "reason": d["reason"]})

            elif d["event"] == "UPDATE":
                target: MemoryItem = d["target"]
                old = target.memory
                target.memory = cand["memory"]
                target.metadata = {**(target.metadata or {}), **(cand.get("metadata") or {}),
                                   "updated_by": "rule"}
                target.embedding = emb or target.embedding
                target.model = model or target.model
                self.store.update(target)
                self._log(target.id, "UPDATE", old, target.memory)
                results.append({"event": "UPDATE", "id": target.id, "memory": target.memory,
                                "old": old, "reason": d["reason"]})

            else:  # NOOP
                results.append({"event": "NOOP", "id": d["target"].id if d["target"] else "",
                                "memory": cand["memory"], "reason": d["reason"]})

        return {"results": results}

    def update(self, memory_id: str, text: str) -> Dict[str, Any]:
        item = self.store.get(memory_id)
        if not item:
            return {"event": "ERROR", "reason": "memory not found"}
        vecs, model = self._embed([text])
        old = item.memory
        item.memory = text
        item.embedding = vecs[0] if vecs else item.embedding
        item.model = model or item.model
        self.store.update(item)
        self._log(memory_id, "UPDATE", old, text)
        return {"event": "UPDATE", "id": memory_id, "memory": text}

    def delete(self, memory_id: str) -> Dict[str, Any]:
        item = self.store.get(memory_id)
        if not item:
            return {"event": "ERROR", "reason": "memory not found"}
        self.store.delete(memory_id)
        self._log(memory_id, "DELETE", item.memory, None)
        return {"event": "DELETE", "id": memory_id, "memory": item.memory}

    # ---------------------------------------------------------------- 读
    def search(self, query: str, user_id: str, limit: int = 5,
               metadata_filter: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        vecs, _ = self._embed([query])
        hits = self.store.search(user_id, query, vecs[0] if vecs else None,
                                 limit=limit, metadata_filter=metadata_filter)
        return [h.to_dict() for h in hits]

    def get_all(self, user_id: str, limit: int = 200) -> List[Dict[str, Any]]:
        return [i.to_dict() for i in self.store.list(user_id=user_id, limit=limit)]

    def history(self, memory_id: str) -> List[Dict[str, Any]]:
        rows = schema.get_conn().execute(
            "SELECT event,old_memory,new_memory,actor,created_at FROM memory_history "
            "WHERE memory_id=? ORDER BY id", (memory_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def forget(self, user_id: str) -> Dict[str, int]:
        return schema.delete_user(user_id)

    def stats(self) -> Dict[str, int]:
        return schema.stats()

    # ---------------------------------------------------------------- 内部
    def _log(self, memory_id: str, event: str, old: Optional[str], new: Optional[str]):
        with schema._lock:
            conn = schema.get_conn()
            conn.execute(
                "INSERT INTO memory_history(memory_id,event,old_memory,new_memory,actor,created_at) "
                "VALUES (?,?,?,?,?,?)",
                (memory_id, event, old, new, "system", schema.now()),
            )
            conn.commit()


manager = MemoryManager()
