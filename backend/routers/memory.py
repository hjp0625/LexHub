"""记忆管理接口（产品入口）：列出 / 删除单条 / 清空。

删除语义（明确区分，避免"删了画像但会话还在"的误解）：
  scope=long_term  只删长期记忆（事实/情景 + 历史），**保留会话原文**
  scope=session    只删本会话原文与摘要，**保留长期记忆**
  scope=all        两者都删（账号注销/彻底清除）

所有操作都做归属校验：登录用户只能操作自己的数据；匿名只能操作本会话。
"""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException

from memory import store as mem_store
from memory.memory_agent import MemoryAgent
from routers.deps import assert_session_access, current_user_id, require_user

router = APIRouter(prefix="/api/memory", tags=["记忆管理"])


def _agent(session_id: str, user_id: str) -> MemoryAgent:
    assert_session_access(session_id, user_id)
    return MemoryAgent(user_id=user_id, session_id=session_id)


@router.get("")
async def list_memories(session_id: str, user_id: str = Depends(current_user_id)):
    """列出当前身份可见的长期记忆（匿名=本会话）。"""
    agent = _agent(session_id, user_id)
    return {
        "scope": agent.scope,
        "count": len(agent.list_memories()),
        "memories": [
            {"id": m["id"], "memory": m["memory"], "metadata": m.get("metadata", {}),
             "updated_at": m.get("updated_at", "")}
            for m in agent.list_memories(limit=100)
        ],
    }


@router.delete("/{memory_id}")
async def delete_memory(memory_id: str, session_id: str, user_id: str = Depends(current_user_id)):
    agent = _agent(session_id, user_id)
    mem = agent.get_memory(memory_id)
    if not mem:
        raise HTTPException(status_code=404, detail={"code": 404, "message": "记忆不存在", "detail": ""})
    if mem.get("user_id") != agent.user_id:
        raise HTTPException(status_code=403, detail={"code": 403, "message": "无权删除该记忆", "detail": ""})
    return agent.delete_memory(memory_id)


@router.delete("")
async def clear(session_id: str, scope: str = "long_term",
                user_id: str = Depends(current_user_id)):
    """清空记忆。scope=long_term | session | all（默认只清长期记忆）。"""
    if scope not in ("long_term", "session", "all"):
        raise HTTPException(status_code=400,
                            detail={"code": 400, "message": "scope 只能是 long_term/session/all"})
    agent = _agent(session_id, user_id)
    result = {"scope": scope}
    if scope in ("long_term", "all"):
        result["long_term"] = agent.clear_memories()
    if scope in ("session", "all"):
        result["session"] = agent.clear_session()
    return result
