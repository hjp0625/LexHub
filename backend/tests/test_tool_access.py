"""执行级权限测试：白名单不只约束"模型看到什么"，也约束"谁能调"。

    python tests/test_tool_access.py
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tools  # noqa: F401,E402  注册副作用
from langchain_core.tools import tool  # noqa: E402

from harness import tool_access, tool_result  # noqa: E402
from harness.registry import registry  # noqa: E402
from harness.tool_wrapper import wrap_tool  # noqa: E402

OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + (f"  {detail}" if detail else ""))


@tool
async def fake_tool(keyword: str) -> str:
    """假工具。"""
    return "ok"


@tool
async def extract_fields(user_input: str, template_id: str) -> str:
    """假 extract_fields（避免真调 LLM）。"""
    return "fields"


def test_unknown_agent_fail_closed():
    print("\n[1] 未知 Agent：fail-closed")
    names = registry.list_tools_for_agent("not_registered_agent")
    check("未知 Agent 拿不到任何工具", names == [], str(names))
    check("已知 Agent 仍正常", len(registry.list_tools_for_agent("legal_agent")) > 0)


def test_execution_permission():
    print("\n[2] 执行级权限（直接调用也拦）")
    tool_result._recent.clear()
    t = wrap_tool(fake_tool)

    token = tool_access.set_agent("legal_agent")
    try:
        out = asyncio.run(t.ainvoke({"keyword": "x"}))
    finally:
        tool_access.reset(token)
    check("legal_agent 调白名单外工具 → permission_denied", "code=permission_denied" in out, out[:70])
    check("被拒绝不执行工具", "ok" not in out.split("\n")[0])

    token = tool_access.set_agent("contract_draft_agent")
    try:
        out2 = asyncio.run(wrap_tool(extract_fields).ainvoke(
            {"user_input": "x", "template_id": "t"}))
    finally:
        tool_access.reset(token)
    check("draft Agent 可调 extract_fields", out2.startswith("[ok]"), out2[:40])


def test_unscoped_allowed_and_counted():
    print("\n[3] 无 Agent 上下文：放行但计数（迁移期兜底）")
    tool_access.reset_stats()
    out = asyncio.run(wrap_tool(fake_tool).ainvoke({"keyword": "x"}))
    check("无上下文可执行", out.startswith("[ok]"), out[:30])
    check("记录了未受控调用", tool_access.unscoped_calls() == 1, str(tool_access.unscoped_calls()))


def test_decorator_scope():
    print("\n[4] with_agent 装饰器")

    @tool_access.with_agent("legal_agent")
    async def business_fn():
        return tool_access.current_agent()

    check("函数内能读到 Agent", asyncio.run(business_fn()) == "legal_agent")
    check("函数结束后上下文复位", tool_access.current_agent() == "")


def test_permission_denied_stats():
    print("\n[5] 拒绝也计入观测")
    stats = tool_result.stats()
    check("统计里有失败记录", stats.get("failed", 0) >= 1, str(stats))


def main():
    test_unknown_agent_fail_closed()
    test_execution_permission()
    test_unscoped_allowed_and_counted()
    test_decorator_scope()
    test_permission_denied_stats()
    print(f"\n结果：通过 {len(OK)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
