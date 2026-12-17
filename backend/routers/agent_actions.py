"""HITL 确认接口：列出待确认动作、确认、拒绝。

配合两阶段流程：
  1) Agent 调用高风险工具 → 工具返回 `[error] code=need_confirm token=...`；
  2) 前端展示给用户，用户点"确认" → POST /api/agent/confirm；
  3) 下一轮同一个 (session, tool, args) 命中 approved → 执行一次。
"""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from harness import hitl
from routers.deps import assert_session_access, current_user_id, require_admin

router = APIRouter(prefix="/api/agent", tags=["HITL 确认"])


class ConfirmRequest(BaseModel):
    session_id: str
    token: str


@router.get("/pending")
async def list_pending(session_id: str, user_id: str = Depends(current_user_id)):
    assert_session_access(session_id, user_id)
    return {"session_id": session_id, "pending": hitl.list_pending(session_id)}


@router.post("/confirm")
async def confirm(req: ConfirmRequest, user_id: str = Depends(current_user_id)):
    assert_session_access(req.session_id, user_id)
    action = hitl.get(req.token)
    if not action:
        raise HTTPException(status_code=404, detail={"code": 404, "message": "待确认动作不存在或已过期"})
    if action.get("session_id") != req.session_id:
        raise HTTPException(status_code=403, detail={"code": 403, "message": "该动作不属于此会话"})
    result = hitl.approve(req.token, user_id)
    if not result:
        raise HTTPException(status_code=410, detail={"code": 410, "message": "动作已过期"})
    return {"status": result.get("status"), "tool": result.get("tool"),
            "args": result.get("args"), "next": "请重新发送上一条消息以继续执行"}


@router.post("/reject")
async def reject(req: ConfirmRequest, user_id: str = Depends(current_user_id)):
    assert_session_access(req.session_id, user_id)
    action = hitl.get(req.token)
    if not action:
        raise HTTPException(status_code=404, detail={"code": 404, "message": "待确认动作不存在"})
    if action.get("session_id") != req.session_id:
        raise HTTPException(status_code=403, detail={"code": 403, "message": "该动作不属于此会话"})
    result = hitl.reject(req.token, user_id)
    return {"status": (result or {}).get("status", "rejected")}


@router.get("/actions/stats")
async def action_stats(admin: str = Depends(require_admin)):
    return {"pending": hitl.stats()}
