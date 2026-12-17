from fastapi import APIRouter, Depends, HTTPException
import httpx

from config import settings, LLM_PROVIDERS
from models.request_models import AccountConfigRequest
from models.response_models import AccountConfigResponse
from routers.deps import require_user_id
from user_llm_config import get_user_llm_config, save_user_llm_config

router = APIRouter(prefix="/api/account", tags=["账户配置"])


def _platform_key(provider: str) -> str:
    info = LLM_PROVIDERS.get(provider, {})
    env_key = info.get("api_key_env", "")
    return getattr(settings, env_key, "") if env_key else ""


@router.get("/providers")
async def get_providers(user_id: str = Depends(require_user_id)):
    result = []
    for key, info in LLM_PROVIDERS.items():
        env_key = info.get("api_key_env", "")
        env_value = getattr(settings, env_key, "") if env_key else ""
        result.append({
            "id": key,
            "name": info["name"],
            "base_url": info["base_url"],
            "models": info["models"],
            "default_model": info["default_model"],
            "key_prefix": info.get("key_prefix", ""),
            "key_hint": info.get("key_hint", ""),
            "has_env_key": bool(env_value),
        })
    return {"providers": result}


@router.put("/config", response_model=AccountConfigResponse)
async def update_account_config(
    req: AccountConfigRequest,
    user_id: str = Depends(require_user_id),
):
    """保存当前登录用户自己的配置，不再接受客户端传入的 email。"""
    if req.provider and req.provider not in LLM_PROVIDERS:
        raise HTTPException(
            status_code=400,
            detail={
                "code": 400,
                "message": "不支持的厂商",
                "detail": f"支持的厂商: {', '.join(LLM_PROVIDERS.keys())}",
            },
        )

    provider = req.provider or settings.LLM_PROVIDER
    provider_info = LLM_PROVIDERS.get(provider, {})
    model_name = (req.model_name or provider_info.get("default_model", "qwen-turbo")).strip()
    if len(model_name) > 100:
        raise HTTPException(status_code=400, detail={"code": 400, "message": "模型名称过长"})

    new_key = (req.llm_api_key or "").strip()
    existing = await get_user_llm_config(user_id)
    same_provider = existing.get("provider") == provider
    preserve_key = bool(new_key)
    clear_key = False

    if not new_key:
        if same_provider and existing.get("has_api_key"):
            preserve_key = True
        elif _platform_key(provider):
            # 平台侧为当前厂商提供了 Key；同时清除旧厂商的个人 Key，避免串用。
            clear_key = True
        else:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": 400,
                    "message": "API Key 未配置",
                    "detail": "请填写 API Key，或先为该厂商配置平台 Key",
                },
            )

    await save_user_llm_config(
        user_id=user_id,
        provider=provider,
        model_name=model_name,
        api_key=new_key if preserve_key and new_key else None,
        clear_api_key=clear_key and not new_key,
    )
    return AccountConfigResponse(message="配置已保存")


@router.get("/config")
async def get_account_config(user_id: str = Depends(require_user_id)):
    """只返回脱敏信息；API Key 明文永不回显。"""
    config = await get_user_llm_config(user_id)
    return {
        "provider": config["provider"],
        "model_name": config["model_name"],
        "has_api_key": config["has_api_key"],
        "api_key_masked": config["api_key_masked"],
        "has_platform_key": config["has_platform_key"],
    }


@router.post("/config/validate")
async def validate_api_key(
    req: AccountConfigRequest,
    user_id: str = Depends(require_user_id),
):
    provider_info = LLM_PROVIDERS.get(req.provider, {})
    if not provider_info:
        return {"valid": False, "message": "不支持的厂商"}

    existing = await get_user_llm_config(user_id)
    api_key = (req.llm_api_key or "").strip()
    if not api_key and existing.get("provider") == req.provider:
        api_key = existing.get("api_key", "")
    if not api_key:
        api_key = _platform_key(req.provider)
    if not api_key:
        return {"valid": False, "message": "请输入 API Key"}

    base_url = provider_info["base_url"]
    model_name = (req.model_name or provider_info["default_model"]).strip()

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            if req.provider == "anthropic":
                response = await client.post(
                    base_url + "/messages",
                    headers={
                        "x-api-key": api_key,
                        "anthropic-version": "2023-06-01",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model_name,
                        "messages": [{"role": "user", "content": "test"}],
                        "max_tokens": 5,
                    },
                )
            else:
                response = await client.post(
                    base_url + "/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model_name,
                        "messages": [{"role": "user", "content": "test"}],
                        "max_tokens": 5,
                    },
                )
        if response.status_code == 200:
            return {"valid": True, "message": f"{provider_info['name']} API Key 验证成功"}
        try:
            error_detail = response.json().get("error", {}).get("message", "未知错误")
        except Exception:
            error_detail = f"HTTP {response.status_code}"
        return {"valid": False, "message": f"验证失败: {error_detail}"}
    except Exception as e:
        return {"valid": False, "message": f"验证请求失败: {str(e)}"}


@router.get("/check-apikey")
async def check_apikey(user_id: str = Depends(require_user_id)):
    config = await get_user_llm_config(user_id)
    provider = config["provider"]
    has_personal = bool(config["has_api_key"])
    has_platform = bool(_platform_key(provider))
    return {
        "configured": has_personal or has_platform,
        "provider": provider,
        "has_personal_key": has_personal,
        "has_platform_key": has_platform,
    }
