"""JWT 签发与校验的单一实现。

密码重置、鉴权依赖和认证中间件都从同一处校验令牌，避免出现
“某个入口校验、另一个入口只看是否带 Authorization”的绕过。
"""
from datetime import datetime, timedelta, timezone
from typing import Optional

from jose import JWTError, jwt

from config import settings


def create_access_token(data: dict) -> str:
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire, "iat": datetime.now(timezone.utc)})
    return jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.ALGORITHM)


def verify_token(token: str) -> Optional[dict]:
    try:
        return jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
    except JWTError:
        return None


def bearer_token(authorization: str) -> str:
    if not authorization:
        return ""
    return authorization[7:].strip() if authorization.lower().startswith("bearer ") else authorization.strip()


def user_id_from_authorization(authorization: str) -> str:
    payload = verify_token(bearer_token(authorization))
    return str((payload or {}).get("sub") or "")
