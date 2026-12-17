"""记忆决策（Mem0 的 update 阶段核心）：ADD / UPDATE / DELETE / NOOP。

Mem0 用 LLM 对比"新事实 vs 相似旧记忆"来决定动作；这里用**规则 + 向量相似度**实现，
接口保持一致，将来换成 LLM 决策只改 `decide()`。

判定表（按优先级）：
  1. 完全相同文本（hash 命中）                     → NOOP
  2. 同 key 且值相同                               → NOOP
  3. 同 key 且值不同（含"改成/换成/不是"等否定词） → UPDATE（旧值进 history）
  4. 不同 key 但语义极相似（≥0.92）                 → UPDATE（合并表述）
  5. 其他                                          → ADD
删除意图（"忘掉/删掉/不用记"）由 manager 单独处理 → DELETE
"""
from typing import Any, Dict, List, Optional

DUPLICATE_THRESHOLD = 0.92   # 不同 key 但语义几乎相同的阈值
FROM_MEMORY = "memory"


def decide(candidate: Dict[str, Any], similar: List[Any], exact_dup: Optional[Any] = None,
           negated: bool = False) -> Dict[str, Any]:
    """返回 {"event": ADD|UPDATE|NOOP, "target": item|None, "reason": str, "score": float}"""
    text = candidate["memory"]
    key = (candidate.get("metadata") or {}).get("key")

    if exact_dup is not None:
        return {"event": "NOOP", "target": exact_dup, "reason": "完全相同（hash 命中）",
                "score": 1.0}

    if not similar:
        return {"event": "ADD", "target": None, "reason": "没有相似记忆", "score": 0.0}

    top = similar[0]
    score = float(getattr(top, "score", 0.0))
    top_key = (top.metadata or {}).get("key")

    if top_key and key and top_key == key:
        if top.memory.split("：", 1)[-1] == text.split("：", 1)[-1]:
            return {"event": "NOOP", "target": top, "reason": "同 key 同值", "score": score}
        return {"event": "UPDATE", "target": top,
                "reason": ("同 key 冲突" + ("（含否定表述）" if negated else "")), "score": score}

    if score >= DUPLICATE_THRESHOLD:
        return {"event": "UPDATE", "target": top, "reason": f"语义高度相似 {score:.2f}",
                "score": score}

    return {"event": "ADD", "target": None, "reason": f"相似度 {score:.2f} 不足", "score": score}
