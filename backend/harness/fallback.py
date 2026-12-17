from typing import AsyncGenerator, List, Optional
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage

from config import settings
from harness.trace import trace_manager


async def fallback_chat(
    message: str,
    system_prompt: str,
    chat_history: List = None,
    session_id: str = "",
    temperature: float = 0.7,
) -> AsyncGenerator[str, None]:
    llm = ChatOpenAI(
        model=settings.get_active_model(),
        openai_api_key=settings.get_active_api_key(),
        openai_api_base=settings.get_active_base_url(),
        streaming=True,
        temperature=temperature,
    )
    fallback_prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content=system_prompt),
        MessagesPlaceholder("chat_history", optional=True),
        ("human", "{input}"),
    ])
    all_messages = fallback_prompt.format_messages(
        input=message,
        chat_history=chat_history or [],
    )
    collected = ""
    async for chunk in llm.astream(all_messages):
        if chunk.content:
            collected += chunk.content
            yield chunk.content

    if session_id:
        trace_manager.add_step(session_id, "output", f"[fallback] {collected[:200]}")


# 协议层关键词（不含 authentication：鉴权错误应显式暴露，而不是静默降级）
_PROTOCOL_MARKERS = ("tool_call", "tool call", "function_call", "function call",
                     "does not support tool", "not supported")


def is_tool_call_error(error: Exception) -> bool:
    """判断是否"工具调用协议"类错误（这类才适合关工具降级）。

    优先按类型判断，其次才看协议关键词；**不再**把 authentication 当作工具协议错误。
    """
    try:
        from harness.tool_errors import ToolError

        if isinstance(error, ToolError):
            return True
    except Exception:
        pass
    try:
        from langchain_core.tools import ToolException

        if isinstance(error, ToolException):
            return True
    except Exception:
        pass

    name = type(error).__name__.lower()
    if "tool" in name and ("call" in name or "exception" in name):
        return True
    msg = str(error).lower()
    return any(m in msg for m in _PROTOCOL_MARKERS)
