import json
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from models.request_models import ChatRequest
from agents.legal_agent import stream_legal_chat
from routers.deps import assert_session_access, current_user_id

router = APIRouter(prefix="/api/agent/compliance", tags=["企业合规检查Agent"])


@router.post("/chat")
async def compliance_chat(req: ChatRequest, user_id: str = Depends(current_user_id)):
    assert_session_access(req.session_id, user_id)
    async def event_generator():
        async for chunk in stream_legal_chat(
            message=req.message,
            session_id=req.session_id,
            history=[h.model_dump() for h in req.history],
            skill_id="corporate_compliance",
            user_id=user_id,
        ):
            data = json.dumps(chunk, ensure_ascii=False)
            yield f"data: {data}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
