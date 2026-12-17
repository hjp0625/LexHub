"""工具注册表：统一包装 + 按 Agent 权限过滤。

改动要点（P0）：
  1. 注册时套 `tool_wrapper.wrap_tool` → 所有工具自动获得超时/异常/压缩/结构化；
  2. 取工具时**以 permission.AGENT_PERMISSIONS 为准**；
     未知 Agent 直接返回空（fail-closed），不再用 ["*"] 兜底。
"""
from typing import Dict, List, Optional

from langchain_core.tools import BaseTool

from harness import permission
from harness.tool_wrapper import wrap_tool


class ToolRegistry:
    _instance = None
    _tools: Dict[str, BaseTool] = {}
    _originals: Dict[str, BaseTool] = {}
    _permissions: Dict[str, List[str]] = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._tools = {}
            cls._instance._originals = {}
            cls._instance._permissions = {}
        return cls._instance

    def register(self, tool: BaseTool, allowed_agents: Optional[List[str]] = None):
        self._originals[tool.name] = tool
        self._tools[tool.name] = wrap_tool(tool)
        self._permissions[tool.name] = allowed_agents or ["*"]

    def get_tool(self, name: str) -> Optional[BaseTool]:
        return self._tools.get(name)

    def get_original(self, name: str) -> Optional[BaseTool]:
        return self._originals.get(name)

    def get_tools_for_agent(self, agent_id: str) -> List[BaseTool]:
        allowed = permission.get_allowed_tools(agent_id)
        if allowed is not None:
            # 已知 Agent：严格按白名单（空集就是没有工具）
            return [self._tools[n] for n in self._tools if n in allowed]
        # 未知 Agent：**fail-closed**，不返回任何工具（之前会退回 ["*"]，是个口子）
        return []

    def get_all_tools(self) -> List[BaseTool]:
        return list(self._tools.values())

    def list_tool_names(self) -> List[str]:
        return list(self._tools.keys())

    def list_tools_for_agent(self, agent_id: str) -> List[str]:
        return [t.name for t in self.get_tools_for_agent(agent_id)]


registry = ToolRegistry()
