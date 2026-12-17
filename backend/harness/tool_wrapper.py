"""工具包装：只做"LangChain 适配"，真正的执行统一在 `harness.tool_service`。

模型侧拿到的仍是文本；预检索/业务流程应直接调 `tool_service.invoke()` 拿结构化结果。
"""
from langchain_core.tools import BaseTool, StructuredTool

from harness import hitl, tool_service

# 兼容旧调用：会话上下文实际存在 hitl 里
set_session = hitl.set_session
current_session = hitl.current_session


def wrap_tool(tool: BaseTool) -> BaseTool:
    name = tool.name
    description = getattr(tool, "description", "") or ""
    schema = getattr(tool, "args_schema", None)

    if getattr(tool, "coroutine", None):
        async def _acall(**kwargs):
            out = await tool_service.invoke(name, kwargs, original=tool)
            return out.to_text()

        return StructuredTool.from_function(
            coroutine=_acall, name=name, description=description, args_schema=schema)

    def _call(**kwargs):
        out = tool_service.invoke_sync(name, kwargs, original=tool)
        return out.to_text()

    return StructuredTool.from_function(
        func=_call, name=name, description=description, args_schema=schema)
