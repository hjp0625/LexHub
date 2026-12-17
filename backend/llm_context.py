"""认证边界 + 用户级 LLM 配置上下文中间件。

1. 除登录、注册外，所有 /api 请求都必须带有效的 Bearer Token（默认拒绝）。
2. 校验通过后，在本次请求的 ContextVar 中装载该用户自己的 LLM 配置，
   请求结束即清理；多用户并发时不会共享 Key 或厂商配置。
"""
from __future__ import annotations

import json
import logging
from typing import Any

from starlette.datastructures import Headers

from config import reset_current_llm_config, set_current_llm_config
from security import bearer_token, verify_token
from user_llm_config import load_user_auth_state

logger = logging.getLogger(__name__)

# 唯一不需要登录即可调用的业务接口。
PUBLIC_API_PATHS = {
    "/api/auth/login",
    "/api/auth/register",
}
# 健康检查、文档等非 /api 路径不经过本中间件的登录检查。
# 预检请求留给外层 CORSMiddleware 处理。


class AuthAndLLMContextMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = (scope.get("path") or "").rstrip("/") or "/"
        method = scope.get("method", "GET").upper()
        protected = path.startswith("/api/") and path not in PUBLIC_API_PATHS and method != "OPTIONS"
        if not protected:
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        token = bearer_token(headers.get("authorization", ""))
        payload = verify_token(token) if token else None
        user_id = str((payload or {}).get("sub") or "")
        if not user_id:
            await self._unauthorized(send)
            return

        auth_state = None
        try:
            auth_state = await load_user_auth_state(user_id)
        except Exception:  # noqa: BLE001
            # 数据库故障时无法确认账号状态，按 fail-closed 处理，不能带着
            # 未验证的令牌继续执行。
            logger.exception("加载用户会话状态失败")
        if auth_state is None:
            await self._unauthorized(send)
            return

        config, token_version = auth_state
        if int((payload or {}).get("tv") or 0) != token_version:
            await self._unauthorized(send)
            return

        context_token = set_current_llm_config(config)
        try:
            await self.app(scope, receive, send)
        finally:
            reset_current_llm_config(context_token)

    @staticmethod
    async def _unauthorized(send):
        body = json.dumps(
            {"detail": {"code": 401, "message": "请先登录或重新登录", "detail": ""}},
            ensure_ascii=False,
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json; charset=utf-8"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    (b"www-authenticate", b"Bearer"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body, "more_body": False})
