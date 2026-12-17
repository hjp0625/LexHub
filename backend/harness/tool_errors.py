"""工具错误类型：用**类型**表达失败，而不是让包装层猜字符串。

之前的问题：
  - 工具返回 "案例检索服务暂时不可用"，包装层用关键词判断 → 换一种措辞就漏判；
  - "未找到相关案例" 是**正常空结果**，却被当成可重试的上游错误 → 白重试。

现在：
  - 工具在失败时 **raise 具体错误**（AuthError / RateLimitError / UpstreamError）；
  - 正常空结果返回空字符串或普通文本（`meta.empty=true`），不算失败；
  - 包装层只做映射，不做语义猜测。
"""
from typing import Any, Dict, Optional


class ToolError(Exception):
    """工具错误的基类。"""
    code: str = "tool_error"
    retryable: bool = False

    def __init__(self, message: str = "", meta: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.message = message or self.code
        self.meta = meta or {}


class AuthError(ToolError):
    """凭据缺失/失效：不重试、不计熔断。"""
    code = "auth_error"
    retryable = False


class RateLimitError(ToolError):
    """限流：可退避重试。"""
    code = "rate_limit"
    retryable = True


class UpstreamError(ToolError):
    """上游故障/超时：可重试，计入熔断。"""
    code = "upstream"
    retryable = True


class InvalidArgsError(ToolError):
    """参数问题：可提示模型修正后重试。"""
    code = "invalid_args"
    retryable = True


class NotConfiguredError(ToolError):
    """能力未配置（如本地库未建）：不重试。"""
    code = "not_configured"
    retryable = False


def from_http_status(status: int, message: str = "") -> ToolError:
    """HTTP 状态码 → 工具错误。"""
    if status in (401, 403):
        return AuthError(message or f"认证失败（HTTP {status}）")
    if status == 429:
        return RateLimitError(message or "触发限流（HTTP 429）")
    if 500 <= status < 600:
        return UpstreamError(message or f"上游错误（HTTP {status}）")
    return ToolError(message or f"HTTP {status}")
