from typing import Dict, List, Optional, Set


# 每个 Agent 能用的工具白名单（**唯一权威**，registry 按它过滤）
# 说明：search_knowledge 是本地 RAG 检索，lookup_law_references 是法条引用提取，
# 属于所有"需要查法条"的 Agent 的基础能力。
# 注：search_knowledge 已并入 search_law（本地优先 + 外部补充），不再单独暴露
_RETRIEVAL = {"search_law", "get_law_detail", "search_case",
              "lookup_law_references"}

AGENT_PERMISSIONS: Dict[str, Set[str]] = {
    "legal_agent": set(_RETRIEVAL),
    "contract_review_agent": set(_RETRIEVAL),
    "contract_draft_agent": set(_RETRIEVAL) | {"extract_fields", "clarify_missing"},
    "contract_compare_agent": set(_RETRIEVAL),
    "doc_interpret_agent": set(_RETRIEVAL),
    "proofread_agent": set(_RETRIEVAL),
    "docgen_agent": set(_RETRIEVAL) | {"extract_fields", "clarify_missing"},
    "planner_agent": {"search_law", "search_case"},
    "executor_agent": set(_RETRIEVAL),
    "reviewer_agent": set(),          # 只做评审，不需要工具
}

import os


def _load_dangerous() -> Set[str]:
    """高风险工具清单：默认空；用 HITL_TOOLS=a,b 配置。"""
    raw = os.getenv("HITL_TOOLS", "")
    return {x.strip() for x in raw.split(",") if x.strip()}


# 需要人工确认的高风险工具（写操作/对外发送/生成正式文书）
DANGEROUS_TOOLS: Set[str] = _load_dangerous()


def mark_dangerous(tool_name: str):
    DANGEROUS_TOOLS.add(tool_name)


def unmark_dangerous(tool_name: str):
    DANGEROUS_TOOLS.discard(tool_name)


def is_known_agent(agent_id: str) -> bool:
    return agent_id in AGENT_PERMISSIONS


def is_tool_allowed(agent_id: str, tool_name: str) -> bool:
    return tool_name in AGENT_PERMISSIONS.get(agent_id, set())


def requires_confirmation(tool_name: str) -> bool:
    return tool_name in DANGEROUS_TOOLS


def get_allowed_tools(agent_id: str) -> Optional[Set[str]]:
    """已知 Agent 返回白名单（可能为空集）；未知 Agent 返回 None（由调用方决定降级策略）。"""
    if agent_id not in AGENT_PERMISSIONS:
        return None
    return AGENT_PERMISSIONS[agent_id]
