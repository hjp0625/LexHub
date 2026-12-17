import os
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class LLMConfig:
    """单次请求生效的用户级 LLM 配置。

    该对象存放在 ContextVar 中，而不是进程级 settings 上，避免多用户并发时
    互相串用 API Key、模型或厂商。
    """

    provider: str
    api_key: str
    model_name: str


_current_llm_config: ContextVar[Optional[LLMConfig]] = ContextVar(
    "current_llm_config", default=None
)


def set_current_llm_config(config: Optional[LLMConfig]) -> Token:
    return _current_llm_config.set(config)


def reset_current_llm_config(token: Token) -> None:
    _current_llm_config.reset(token)


def get_current_llm_config() -> Optional[LLMConfig]:
    return _current_llm_config.get()


LLM_PROVIDERS = {
    "dashscope": {
        "name": "阿里云百炼 (DashScope)",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "models": ["qwen-turbo", "qwen-plus", "qwen-max", "qwen-long", "qwen-max-longcontext"],
        "default_model": "qwen-turbo",
        "key_prefix": "sk-",
        "key_hint": "sk-开头的 API Key",
        "api_key_env": "DASHSCOPE_API_KEY",
    },
    "tencent_hunyuan": {
        "name": "腾讯混元 (Hunyuan)",
        "base_url": "https://api.hunyuan.cloud.tencent.com/v1",
        "models": ["hunyuan-lite", "hunyuan-standard", "hunyuan-pro", "hunyuan-turbo", "hunyuan-turbo-latest"],
        "default_model": "hunyuan-lite",
        "key_prefix": "",
        "key_hint": "腾讯云 API Key",
        "api_key_env": "TENCENT_HUNYUAN_API_KEY",
    },
    "openai": {
        "name": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "models": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo"],
        "default_model": "gpt-4o-mini",
        "key_prefix": "sk-",
        "key_hint": "sk-开头的 API Key",
        "api_key_env": "OPENAI_API_KEY",
    },
    "deepseek": {
        "name": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "models": ["deepseek-chat", "deepseek-reasoner"],
        "default_model": "deepseek-chat",
        "key_prefix": "sk-",
        "key_hint": "sk-开头的 API Key",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
    "zhipu": {
        "name": "智谱 AI (GLM)",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "models": ["glm-4-plus", "glm-4-flash", "glm-4-long", "glm-4"],
        "default_model": "glm-4-flash",
        "key_prefix": "",
        "key_hint": "智谱 API Key (xxx.xxxxx格式)",
        "api_key_env": "ZHIPU_API_KEY",
    },
    "moonshot": {
        "name": "Moonshot (Kimi)",
        "base_url": "https://api.moonshot.cn/v1",
        "models": ["moonshot-v1-8k", "moonshot-v1-32k", "moonshot-v1-128k"],
        "default_model": "moonshot-v1-8k",
        "key_prefix": "sk-",
        "key_hint": "sk-开头的 API Key",
        "api_key_env": "MOONSHOT_API_KEY",
    },
    "minimax": {
        "name": "MiniMax",
        "base_url": "https://api.minimax.chat/v1",
        "models": ["MiniMax-Text-01", "abab6.5s-chat"],
        "default_model": "MiniMax-Text-01",
        "key_prefix": "",
        "key_hint": "MiniMax API Key",
        "api_key_env": "MINIMAX_API_KEY",
    },
    "anthropic": {
        "name": "Anthropic (Claude)",
        "base_url": "https://api.anthropic.com/v1",
        "models": ["claude-sonnet-4-20250514", "claude-3-5-haiku-20241022"],
        "default_model": "claude-sonnet-4-20250514",
        "key_prefix": "sk-ant-",
        "key_hint": "sk-ant-开头的 API Key",
        "api_key_env": "ANTHROPIC_API_KEY",
    },
    "google": {
        "name": "Google (Gemini)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "models": ["gemini-2.0-flash", "gemini-2.0-flash-lite", "gemini-1.5-pro"],
        "default_model": "gemini-2.0-flash",
        "key_prefix": "AI",
        "key_hint": "AI开头的 API Key",
        "api_key_env": "GOOGLE_API_KEY",
    },
}


class Settings:
    DASHSCOPE_API_KEY: str = os.getenv("DASHSCOPE_API_KEY", "")
    TENCENT_HUNYUAN_API_KEY: str = os.getenv("TENCENT_HUNYUAN_API_KEY", "")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    DEEPSEEK_API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "")
    ZHIPU_API_KEY: str = os.getenv("ZHIPU_API_KEY", "")
    MOONSHOT_API_KEY: str = os.getenv("MOONSHOT_API_KEY", "")
    MINIMAX_API_KEY: str = os.getenv("MINIMAX_API_KEY", "")
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")

    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "dashscope")
    LLM_MODEL_NAME: str = os.getenv("LLM_MODEL_NAME", "qwen-turbo")
    # 没显式配 LLM_BASE_URL 时，按当前 provider 取默认值（否则切到 deepseek 仍打到 dashscope）
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL") or LLM_PROVIDERS.get(
        os.getenv("LLM_PROVIDER", "dashscope"), LLM_PROVIDERS["dashscope"])["base_url"]

    DELI_API_KEY: str = os.getenv("DELI_API_KEY", "")
    DELI_APPID: str = os.getenv("DELI_APPID", "")
    DELI_SECRET: str = os.getenv("DELI_SECRET", "")

    APP_ENV: str = os.getenv("APP_ENV", "development")
    SECRET_KEY: str = os.getenv("SECRET_KEY", "your-jwt-secret-key-here")
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440"))
    # 与 JWT 签名密钥分离；生产环境必须显式提供，修改后已存 API Key 将无法解密。
    API_KEY_ENCRYPTION_KEY: str = os.getenv("API_KEY_ENCRYPTION_KEY", "")
    ADMIN_EMAILS: str = os.getenv("ADMIN_EMAILS", "")
    CORS_ORIGINS: str = os.getenv(
        "BACKEND_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:5174,http://localhost:3000",
    )

    BACKEND_PORT: int = int(os.getenv("BACKEND_PORT", "8000"))

    ALGORITHM: str = "HS256"

    DB_HOST: str = os.getenv("DB_HOST", "localhost")
    DB_PORT: int = int(os.getenv("DB_PORT", "3306"))
    DB_USER: str = os.getenv("DB_USER", "root")
    DB_PASSWORD: str = os.getenv("DB_PASSWORD", "")
    DB_NAME: str = os.getenv("DB_NAME", "lax_user_db")

    @property
    def is_production(self) -> bool:
        return self.APP_ENV.lower() in {"production", "prod"}

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    @property
    def admin_emails(self) -> set[str]:
        return {email.strip().lower() for email in self.ADMIN_EMAILS.split(",") if email.strip()}

    def is_admin_email(self, email: str) -> bool:
        return bool(email) and email.strip().lower() in self.admin_emails

    def validate_runtime(self) -> None:
        """生产环境启动前的 fail-closed 配置校验。"""
        if not self.is_production:
            return
        if self.SECRET_KEY == "your-jwt-secret-key-here" or len(self.SECRET_KEY) < 32:
            raise RuntimeError("生产环境必须设置至少 32 字符的随机 SECRET_KEY")
        if not self.API_KEY_ENCRYPTION_KEY:
            raise RuntimeError("生产环境必须设置独立的 API_KEY_ENCRYPTION_KEY")
        if not self.cors_origins or "*" in self.cors_origins:
            raise RuntimeError("生产环境必须显式配置 BACKEND_CORS_ORIGINS，且不能使用 *")

    def _provider_env_key(self, provider: str) -> str:
        env_key = LLM_PROVIDERS.get(provider, {}).get("api_key_env", "")
        return getattr(self, env_key, "") if env_key else ""

    def get_active_provider(self) -> str:
        config = get_current_llm_config()
        if config and config.provider:
            return config.provider
        return self.LLM_PROVIDER

    def get_active_api_key(self) -> str:
        config = get_current_llm_config()
        provider = config.provider if config and config.provider else self.LLM_PROVIDER
        if config and config.api_key:
            return config.api_key
        # 只允许回退到当前厂商自己的平台 Key，绝不把其他厂商的 Key 发错端点。
        return self._provider_env_key(provider)

    def get_active_base_url(self) -> str:
        config = get_current_llm_config()
        if config and config.provider:
            return LLM_PROVIDERS.get(config.provider, {}).get("base_url", self.LLM_BASE_URL)
        return self.LLM_BASE_URL

    def get_active_model(self) -> str:
        config = get_current_llm_config()
        if config and config.model_name:
            return config.model_name
        return self.LLM_MODEL_NAME

    def is_api_key_configured(self) -> bool:
        return bool(self.get_active_api_key())

    def get_provider_info(self, provider: str) -> dict:
        return LLM_PROVIDERS.get(provider, {})


settings = Settings()


def get_llm(**kwargs):
    """创建 LLM 客户端，自动使用 urllib transport 解决 httpx 连接问题"""
    from langchain_openai import ChatOpenAI
    from utils.urllib_transport import get_http_client

    api_key = kwargs.pop("api_key", None) or settings.get_active_api_key()
    base_url = kwargs.pop("base_url", None) or settings.get_active_base_url()
    model_name = kwargs.pop("model_name", None) or settings.get_active_model()

    return ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=base_url,
        http_async_client=get_http_client(async_client=True),
        http_client=get_http_client(async_client=False),
        **kwargs,
    )
