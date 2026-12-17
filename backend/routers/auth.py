import hashlib
import hmac
import secrets
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException

from config import settings
from database import execute_query, get_pool
from models.request_models import ChangePasswordRequest, LoginRequest, RegisterRequest
from models.response_models import ErrorResponse, LoginResponse, RegisterResponse, UserInfo
from routers.deps import require_user_id
from security import create_access_token as _create_access_token

router = APIRouter(prefix="/api/auth", tags=["认证"])

MIN_PASSWORD_LENGTH = 8


def _hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    hashed = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100000)
    return f"{salt}${hashed.hex()}"


def _verify_password(plain: str, hashed: str) -> bool:
    try:
        salt, stored_hash = hashed.split("$")
        computed = hashlib.pbkdf2_hmac("sha256", plain.encode("utf-8"), salt.encode("utf-8"), 100000)
        return hmac.compare_digest(computed.hex(), stored_hash)
    except Exception:
        return False


_memory_users: dict[str, dict] = {}


async def _get_user_by_email(email: str) -> Optional[dict]:
    pool = await get_pool()
    if pool:
        return await execute_query(
            "SELECT * FROM users WHERE email = %s AND is_active = 1",
            (email,),
            fetch="one",
        )
    return _memory_users.get(email)


async def _create_user(name: str, email: str, password: str, plan: str = "免费版") -> dict:
    password_hash = _hash_password(password)
    pool = await get_pool()
    if pool:
        await execute_query(
            "INSERT INTO users (name, email, password_hash, plan) VALUES (%s, %s, %s, %s)",
            (name, email, password_hash, plan),
            fetch="none",
        )
        return {"name": name, "email": email, "plan": plan}
    _memory_users[email] = {
        "name": name,
        "email": email,
        "password_hash": password_hash,
        "plan": plan,
        "token_version": 0,
    }
    return {"name": name, "email": email, "plan": plan, "token_version": 0}


def _user_info(user: dict, fallback_email: str = "") -> UserInfo:
    email = str(user.get("email") or fallback_email)
    return UserInfo(
        name=user.get("name", ""),
        email=email,
        plan=user.get("plan", "免费版"),
        is_admin=settings.is_admin_email(email),
    )


@router.post("/login", response_model=LoginResponse, responses={401: {"model": ErrorResponse}})
async def login(req: LoginRequest):
    user = await _get_user_by_email(req.email)
    if not user:
        raise HTTPException(
            status_code=401,
            detail={"code": 401, "message": "认证失败", "detail": "邮箱或密码错误"},
        )

    stored_hash = user.get("password_hash", "") or user.get("password", "")
    if not _verify_password(req.password, stored_hash):
        raise HTTPException(
            status_code=401,
            detail={"code": 401, "message": "认证失败", "detail": "邮箱或密码错误"},
        )

    token = _create_access_token({
        "sub": req.email,
        "name": user.get("name", ""),
        "tv": int(user.get("token_version") or 0),
    })
    return LoginResponse(access_token=token, token_type="bearer", user=_user_info(user, req.email))


@router.post("/register", response_model=RegisterResponse, responses={400: {"model": ErrorResponse}})
async def register(req: RegisterRequest):
    if settings.is_admin_email(req.email):
        # 管理员身份绑定邮箱，而系统目前没有邮箱验证；禁止自助注册保留邮箱，
        # 否则攻击者可以先注册管理员邮箱再获得管理接口权限。
        raise HTTPException(
            status_code=400,
            detail={"code": 400, "message": "注册失败", "detail": "该邮箱为管理员保留，不接受自助注册"},
        )

    existing = await _get_user_by_email(req.email)
    if existing:
        raise HTTPException(
            status_code=400,
            detail={"code": 400, "message": "注册失败", "detail": "该邮箱已被注册"},
        )

    if len(req.password) < MIN_PASSWORD_LENGTH:
        raise HTTPException(
            status_code=400,
            detail={
                "code": 400,
                "message": "注册失败",
                "detail": f"密码长度不能少于{MIN_PASSWORD_LENGTH}位",
            },
        )

    user = await _create_user(req.name, req.email, req.password)
    return RegisterResponse(message="注册成功", user=_user_info(user, req.email))


@router.post("/change-password", responses={400: {"model": ErrorResponse}, 401: {"model": ErrorResponse}})
async def change_password(req: ChangePasswordRequest, user_id: str = Depends(require_user_id)):
    """已登录用户修改密码。

    原“仅凭邮箱即可重置密码”的接口已移除；没有邮件验证通道时，不提供
    无法证明邮箱所有权的在线重置。忘记密码需要接入独立的邮件/短信一次性
    令牌流程后再开放。
    """
    user = await _get_user_by_email(user_id)
    if not user:
        raise HTTPException(status_code=401, detail={"code": 401, "message": "用户不存在", "detail": ""})
    stored_hash = user.get("password_hash", "") or user.get("password", "")
    if not _verify_password(req.current_password, stored_hash):
        raise HTTPException(
            status_code=400,
            detail={"code": 400, "message": "修改失败", "detail": "当前密码不正确"},
        )
    if len(req.new_password) < MIN_PASSWORD_LENGTH:
        raise HTTPException(
            status_code=400,
            detail={"code": 400, "message": "修改失败", "detail": f"新密码长度不能少于{MIN_PASSWORD_LENGTH}位"},
        )
    if req.new_password == req.current_password:
        raise HTTPException(
            status_code=400,
            detail={"code": 400, "message": "修改失败", "detail": "新密码不能与当前密码相同"},
        )

    new_hash = _hash_password(req.new_password)
    pool = await get_pool()
    if pool:
        await execute_query(
            "UPDATE users SET password_hash = %s, token_version = token_version + 1 WHERE email = %s",
            (new_hash, user_id),
            fetch="none",
        )
    else:
        _memory_users[user_id]["password_hash"] = new_hash
        _memory_users[user_id]["token_version"] = int(
            _memory_users[user_id].get("token_version") or 0
        ) + 1
    return {"message": "密码修改成功，所有登录会话已失效，请重新登录"}


@router.post("/logout")
async def logout(user_id: str = Depends(require_user_id)):
    """服务端注销：递增会话版本，使当前及已泄漏的令牌一并失效。"""
    pool = await get_pool()
    if pool:
        await execute_query(
            "UPDATE users SET token_version = token_version + 1 WHERE email = %s",
            (user_id,),
            fetch="none",
        )
    else:
        user = _memory_users.get(user_id)
        if not user:
            raise HTTPException(status_code=401, detail={"code": 401, "message": "用户不存在", "detail": ""})
        user["token_version"] = int(user.get("token_version") or 0) + 1
    return {"message": "已退出所有登录会话"}


@router.get("/me", response_model=UserInfo, responses={401: {"model": ErrorResponse}})
async def get_current_user(user_id: str = Depends(require_user_id)):
    user = await _get_user_by_email(user_id)
    if not user:
        raise HTTPException(status_code=401, detail={"code": 401, "message": "用户不存在", "detail": ""})
    return _user_info(user, user_id)
