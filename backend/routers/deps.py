"""路由公共依赖：从 Authorization 解析可信用户身份。

全局认证中间件已阻止匿名访问 /api；这里的依赖再做一次本地校验，
使单个路由在直接测试、内部编排时也不会意外变成匿名可调用。
"""
from fastapi import Depends, Header, HTTPException

from config import settings
from memory import store as mem_store
from security import bearer_token, verify_token


def current_user_id(authorization: str = Header(default="")) -> str:
    """解析可选用户身份；仅用于少数需要兼容匿名的内部流程。"""
    payload = verify_token(bearer_token(authorization)) if authorization else None
    return str((payload or {}).get("sub") or "")


def require_user_id(authorization: str = Header(default="")) -> str:
    user_id = current_user_id(authorization)
    if not user_id:
        raise HTTPException(
            status_code=401,
            detail={"code": 401, "message": "请先登录", "detail": ""},
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user_id


def require_user(user_id: str) -> str:
    if not user_id:
        raise HTTPException(status_code=401, detail={"code": 401, "message": "请先登录", "detail": ""})
    return user_id


def require_admin(user_id: str = Depends(require_user_id)) -> str:
    if not settings.is_admin_email(user_id):
        raise HTTPException(
            status_code=403,
            detail={"code": 403, "message": "无权访问该资源", "detail": ""},
        )
    return user_id


def assert_session_access(session_id: str, user_id: str) -> str:
    """会话归属校验：登录用户之间、登录与匿名之间都不能互读会话。

    在**建立流式响应之前**调用，越权直接 403，不会先泄一半数据。
    """
    if not session_id:
        raise HTTPException(status_code=400, detail={"code": 400, "message": "缺少 session_id"})
    owner = user_id or f"anon:{session_id}"
    try:
        mem_store.bind_session(session_id, owner)
    except mem_store.SessionOwnershipError:
        raise HTTPException(
            status_code=403,
            detail={"code": 403, "message": "无权访问该会话（会话归属其他用户）", "detail": ""},
        )
    return user_id
