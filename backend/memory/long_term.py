"""长期记忆适配层（对外保持旧 API，内部走 Mem0 式 manager）。

为什么保留这一层：
  1. `memory_agent.py` 和测试用的是 remember_facts / recall / profile 这些名字，
     换底层实现不该影响调用方（依赖倒置）；
  2. 想换回裸 SQLite 或 Mem0 官方库时，只改这个文件。
"""
from typing import Any, Dict, List

from memory import extractor, manager as manager_mod

EMBED_ENABLED = manager_mod.EMBED_ENABLED
_manager = manager_mod.manager


def extract_facts(message: str) -> Dict[str, str]:
    """兼容旧接口：返回 {key: value}。"""
    out = {}
    for c in extractor.extract(message):
        key = (c.get("metadata") or {}).get("key")
        if key:
            out[key] = c["memory"].split("：", 1)[-1]
    return out


def remember_facts(user_id: str, facts: Dict[str, str], kind: str = "fact") -> List[Dict[str, Any]]:
    if not facts:
        return []
    labels = extractor.LABELS
    candidates = [{"memory": f"{labels.get(k, k)}：{v}",
                   "metadata": {"key": k, "kind": kind, "source": "rule"}}
                  for k, v in facts.items()]
    res = _manager.add_candidates(candidates, user_id)
    return res["results"]


def remember_episode(user_id: str, session_id: str, question: str, answer: str,
                     meta: Dict[str, Any] = None) -> str:
    summary = f"问：{question[:80]}｜答：{answer[:80]}"
    cand = [{"memory": summary, "metadata": {"key": "episode", "kind": "episode",
                                             "session_id": session_id,
                                             **(meta or {})}}]
    res = _manager.add_candidates(cand, user_id, run_id=session_id)
    return res["results"][0]["id"] if res["results"] else ""


def recall(user_id: str, query: str, top_k: int = 5) -> Dict[str, Any]:
    hits = _manager.search(query, user_id, limit=max(top_k * 2, 6))
    facts = [h for h in hits if (h.get("metadata") or {}).get("kind") != "episode"][:top_k]
    episodes = [h for h in hits if (h.get("metadata") or {}).get("kind") == "episode"][:top_k]
    mode = "semantic" if all(h.get("id") for h in hits) and EMBED_ENABLED else "lexical"
    return {
        "facts": [{"key": (h["metadata"] or {}).get("key", ""),
                   "value": h["memory"].split("：", 1)[-1],
                   "kind": (h["metadata"] or {}).get("kind", ""), "score": round(h.get("score", 0), 3)}
                  for h in facts],
        "episodes": [{"summary": h["memory"], "created_at": h.get("created_at", ""),
                      "score": round(h.get("score", 0), 3)} for h in episodes],
        "mode": mode,
    }


def profile(user_id: str) -> Dict[str, str]:
    """{key: value}，来自 kind=fact 的记忆。"""
    out = {}
    for m in _manager.get_all(user_id, limit=300):
        meta = m.get("metadata") or {}
        if meta.get("kind") == "episode":
            continue
        key = meta.get("key")
        if key:
            out[key] = m["memory"].split("：", 1)[-1]
    return out


def forget(user_id: str) -> Dict[str, int]:
    return _manager.forget(user_id)


def stats() -> Dict[str, int]:
    return _manager.stats()
