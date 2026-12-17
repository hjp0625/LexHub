"""用户级 LLM 配置的加密存储。

API Key 只以 ``enc:v1:<fernet token>`` 形式落库，任何接口都不回显明文。
密文密钥优先取 ``API_KEY_ENCRYPTION_KEY``；开发环境暂时没有该配置时，
从 ``SECRET_KEY`` 派生，便于本地启动。生产环境由 Settings.validate_runtime
强制要求独立密钥。
"""
from __future__ import annotations

import base64
import hashlib
import logging
from typing import Any, Optional

from cryptography.fernet import Fernet, InvalidToken

from config import LLMConfig, LLM_PROVIDERS, settings
from database import execute_query, get_pool

logger = logging.getLogger(__name__)

ENC_PREFIX = "enc:v1:"

# 仅供数据库不可用时的开发/测试进程内存模式使用；写入值同样是密文。
_memory_configs: dict[str, dict[str, str]] = {}


def _fernet() -> Fernet:
    material = settings.API_KEY_ENCRYPTION_KEY or settings.SECRET_KEY
    key = base64.urlsafe_b64encode(hashlib.sha256(material.encode("utf-8")).digest())
    return Fernet(key)


def encrypt_api_key(api_key: str) -> str:
    if not api_key:
        return ""
    if api_key.startswith(ENC_PREFIX):
        return api_key
    return ENC_PREFIX + _fernet().encrypt(api_key.encode("utf-8")).decode("ascii")


def decrypt_api_key(value: str) -> str:
    if not value:
        return ""
    if not value.startswith(ENC_PREFIX):
        # 兼容尚未迁移的历史明文；启动迁移会把它们全部加密。
        return value
    try:
        return _fernet().decrypt(value[len(ENC_PREFIX):].encode("ascii")).decode("utf-8")
    except (InvalidToken, ValueError):
        logger.error("无法解密已保存的 LLM API Key；加密密钥可能已变更")
        return ""


def mask_api_key(api_key: str) -> str:
    if not api_key:
        return ""
    if len(api_key) <= 8:
        return "*" * len(api_key)
    return f"{api_key[:3]}...{api_key[-4:]}"


def _normalize_provider(provider: str) -> str:
    return provider if provider in LLM_PROVIDERS else settings.LLM_PROVIDER


def _to_llm_config(row: dict[str, Any]) -> Optional[LLMConfig]:
    provider = _normalize_provider(str(row.get("llm_provider") or settings.LLM_PROVIDER))
    model_name = str(row.get("model_name") or "")
    api_key = decrypt_api_key(str(row.get("api_key") or ""))
    if not model_name:
        model_name = LLM_PROVIDERS.get(provider, {}).get("default_model", settings.LLM_MODEL_NAME)
    return LLMConfig(provider=provider, api_key=api_key, model_name=model_name)


async def load_user_auth_state(user_id: str) -> Optional[tuple[Optional[LLMConfig], int]]:
    """一次查询同时取得用户是否有效、会话版本和 LLM 配置。

    返回 None 表示用户不存在或已停用；调用方必须拒绝该令牌。
    """
    if not user_id:
        return None
    pool = await get_pool()
    if pool:
        row = await execute_query(
            "SELECT llm_provider, api_key, model_name, token_version "
            "FROM users WHERE email = %s AND is_active = 1",
            (user_id,),
            fetch="one",
        )
        if not row:
            return None
        return _to_llm_config(row), int(row.get("token_version") or 0)

    # 内存模式仅用于无 MySQL 的开发/测试，用户仍必须真实存在。
    from routers import auth

    user = auth._memory_users.get(user_id)
    if not user:
        return None
    row = _memory_configs.get(user_id)
    return (_to_llm_config(row) if row else None), int(user.get("token_version") or 0)


async def get_user_llm_config(user_id: str) -> dict[str, str]:
    """返回账号设置页所需的脱敏视图。"""
    pool = await get_pool()
    if pool:
        row = await execute_query(
            "SELECT llm_provider, api_key, model_name FROM users WHERE email = %s",
            (user_id,),
            fetch="one",
        )
    else:
        row = _memory_configs.get(user_id)
    row = row or {}
    raw_key = str(row.get("api_key") or "")
    api_key = decrypt_api_key(raw_key)
    provider = _normalize_provider(str(row.get("llm_provider") or settings.LLM_PROVIDER))
    model_name = str(row.get("model_name") or "") or LLM_PROVIDERS.get(provider, {}).get(
        "default_model", settings.LLM_MODEL_NAME
    )
    provider_info = LLM_PROVIDERS.get(provider, {})
    env_key = provider_info.get("api_key_env", "")
    has_platform_key = bool(env_key and getattr(settings, env_key, ""))
    return {
        "provider": provider,
        "model_name": model_name,
        "api_key": api_key,
        "has_api_key": bool(api_key),
        "api_key_masked": mask_api_key(api_key),
        "has_platform_key": has_platform_key,
    }


async def save_user_llm_config(
    user_id: str,
    provider: str,
    model_name: str,
    api_key: Optional[str] = None,
    clear_api_key: bool = False,
) -> None:
    """保存配置。api_key=None 表示保留/按空处理；空 Key 由调用方决定语义。"""
    if api_key:
        stored_key = encrypt_api_key(api_key)
    elif clear_api_key:
        stored_key = ""
    else:
        current = await get_user_llm_config(user_id)
        stored_key = encrypt_api_key(current.get("api_key", "")) if current.get("has_api_key") else ""

    pool = await get_pool()
    if pool:
        await execute_query(
            "UPDATE users SET llm_provider = %s, api_key = %s, model_name = %s WHERE email = %s",
            (provider, stored_key, model_name, user_id),
            fetch="none",
        )
    else:
        _memory_configs[user_id] = {
            "llm_provider": provider,
            "api_key": stored_key,
            "model_name": model_name,
        }


async def _migrate_plaintext_keys() -> int:
    """把历史明文 api_key 加密；重复执行幂等。"""
    pool = await get_pool()
    if pool:
        rows = await execute_query(
            "SELECT email, api_key FROM users WHERE api_key <> ''",
            fetch="all",
        ) or []
        changed = 0
        for row in rows:
            raw = str(row.get("api_key") or "")
            if not raw or raw.startswith(ENC_PREFIX):
                continue
            await execute_query(
                "UPDATE users SET api_key = %s WHERE email = %s",
                (encrypt_api_key(raw), row.get("email")),
                fetch="none",
            )
            changed += 1
        return changed

    changed = 0
    for row in _memory_configs.values():
        raw = str(row.get("api_key") or "")
        if raw and not raw.startswith(ENC_PREFIX):
            row["api_key"] = encrypt_api_key(raw)
            changed += 1
    return changed


async def migrate_plaintext_api_keys() -> None:
    try:
        changed = await _migrate_plaintext_keys()
        if changed:
            logger.info("已加密迁移 %d 条历史明文 LLM API Key", changed)
    except Exception:  # noqa: BLE001
        logger.exception("历史 API Key 加密迁移失败；不会输出密钥内容")
