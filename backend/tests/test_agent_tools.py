"""P0 工具层测试：权限过滤、结构化返回、结果压缩、超时。

    python tests/test_agent_tools.py
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 触发工具注册（与 main.py 一致）
import tools.deli_tools  # noqa: F401,E402
import tools.knowledge_tool  # noqa: F401,E402
import tools.law_lookup_tool  # noqa: F401,E402
import tools.nlu_tools  # noqa: F401,E402
from langchain_core.tools import tool  # noqa: E402

from harness import permission, tool_result  # noqa: E402
from harness.registry import registry  # noqa: E402
from harness.tool_wrapper import wrap_tool  # noqa: E402

OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + (f"  {detail}" if detail else ""))


# ---------------------------------------------------------------- 假工具
@tool
async def fake_long(keyword: str) -> str:
    """返回很长的多段文本（模拟一次大检索）。"""
    return "\n\n".join(f"第{i}段：" + "法条内容" * 80 for i in range(5))


@tool
async def fake_list(keyword: str) -> str:
    """返回列表型结果（模拟多条命中）。"""
    return "\n\n".join(f"{i}. 命中结果{i}" for i in range(1, 6))


@tool
async def fake_boom(keyword: str) -> str:
    """总是抛异常。"""
    raise ValueError("上游 500")


@tool
async def fake_slow(keyword: str) -> str:
    """睡很久，用于超时测试。"""
    await asyncio.sleep(1.5)
    return "终于好了"


@tool
def fake_sync(keyword: str) -> str:
    """同步工具。"""
    return "同步结果"


def test_permission():
    print("\n[1] 权限过滤（permission.py 成为唯一权威）")
    legal = set(registry.list_tools_for_agent("legal_agent"))
    # search_knowledge 已并入 search_law（本地优先 + 外部补充），不再暴露
    expected = {"search_law", "get_law_detail", "search_case", "lookup_law_references"}
    check("legal_agent 工具集", legal == expected, str(sorted(legal)))
    check("legal_agent 拿不到 extract_fields", "extract_fields" not in legal)

    draft = set(registry.list_tools_for_agent("contract_draft_agent"))
    check("draft 有 extract_fields", "extract_fields" in draft)
    check("draft 有 clarify_missing", "clarify_missing" in draft)

    check("reviewer 无工具", registry.list_tools_for_agent("reviewer_agent") == [])
    # 未知 Agent 现在 fail-closed：不返回任何工具（不再用 ["*"] 兜底）
    unknown = registry.list_tools_for_agent("unknown_agent")
    check("未知 Agent 无工具（fail-closed）", unknown == [], str(unknown))

    check("白名单函数：已知返回集合", permission.get_allowed_tools("legal_agent") is not None)
    check("白名单函数：未知返回 None", permission.get_allowed_tools("nobody") is None)


def test_wrapper_and_compress():
    print("\n[2] 结构化返回 + 压缩")
    long_tool = wrap_tool(fake_long)
    out = asyncio.run(long_tool.ainvoke({"keyword": "x"}))
    check("长文本标记 ok", out.startswith("[ok]"), out[:30])
    check("长文本被压缩到 3 段", out.count("段：") <= 3, f"{out.count('段：')} 段")
    check("压缩后长度受控", len(out) <= tool_result.MAX_CHARS + 200, str(len(out)))
    check("带压缩提示", "已压缩" in out or "已保留" in out, out[:60])

    list_tool = wrap_tool(fake_list)
    out2 = asyncio.run(list_tool.ainvoke({"keyword": "x"}))
    check("列表只保留前 3 条", out2.count("命中结果") <= 3, f"{out2.count('命中结果')} 条")
    check("列表标注总数", "共 5" in out2, out2[-40:])

    boom = wrap_tool(fake_boom)
    out3 = asyncio.run(boom.ainvoke({"keyword": "x"}))
    check("异常转 [error]", out3.startswith("[error]"), out3[:60])
    check("错误带 code", "code=exception" in out3, out3)
    check("异常归类不可重试", "retryable=false" in out3, out3)

    sync_tool = wrap_tool(fake_sync)
    check("同步工具可用", sync_tool.invoke({"keyword": "x"}).startswith("[ok]"))


def test_timeout():
    print("\n[3] 超时")
    old = os.getenv("TOOL_TIMEOUT")
    os.environ["TOOL_TIMEOUT"] = "0.3"
    try:
        slow = wrap_tool(fake_slow)
        out = asyncio.run(slow.ainvoke({"keyword": "x"}))
        check("超时转 [error]", out.startswith("[error]"), out[:60])
        check("超时 code=timeout", "code=timeout" in out, out)
        check("超时可重试", "retryable=true" in out, out)
    finally:
        if old is None:
            os.environ.pop("TOOL_TIMEOUT", None)
        else:
            os.environ["TOOL_TIMEOUT"] = old


def test_invalid_args():
    print("\n[3.5] 参数业务校验")
    calls = {"n": 0}

    @tool
    async def fake_counted(keyword: str) -> str:
        """计数用。"""
        calls["n"] += 1
        return "ok"

    t = wrap_tool(fake_counted)
    out = asyncio.run(t.ainvoke({"keyword": "   "}))
    check("空参数被拒", out.startswith("[error]") and "invalid_args" in out, out[:60])
    check("空参数不进入工具", calls["n"] == 0, str(calls["n"]))
    out2 = asyncio.run(t.ainvoke({"keyword": "租赁"}))
    check("正常参数可进入", out2.startswith("[ok]") and calls["n"] == 1, out2[:30])


def test_observability():
    print("\n[4] 调用观测")
    calls = tool_result.recent_calls(10)
    check("记录了调用", len(calls) >= 4, str(len(calls)))
    check("记录含成败", all("ok" in c for c in calls))
    check("记录含耗时", all("elapsed_ms" in c for c in calls))
    s = tool_result.stats()
    check("统计可用", s["total"] >= 4 and "fail_rate" in s, str(s))


def test_registry_wrapped():
    print("\n[5] 注册表返回的是包装后的工具")
    t = registry.get_tool("search_law")
    orig = registry.get_original("search_law")
    check("注册表有包装版", t is not None)
    check("包装版与原始版不同", t is not orig)
    check("名称保持一致", t.name == "search_law")
    check("描述保持一致", (t.description or "")[:20] == (orig.description or "")[:20])


def main():
    test_permission()
    test_wrapper_and_compress()
    test_timeout()
    test_invalid_args()
    test_observability()
    test_registry_wrapped()
    print(f"\n结果：通过 {len(OK)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
