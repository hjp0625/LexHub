"""P1 运行守卫测试：预算（步数/时间/token）、循环检测、无进展、自动重试。

    python tests/test_agent_guard.py
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.tools import tool  # noqa: E402

from harness import breaker as breaker_mod  # noqa: E402
from harness import run_guard  # noqa: E402
from harness.tool_errors import AuthError, UpstreamError  # noqa: E402
from harness.tool_wrapper import wrap_tool  # noqa: E402

OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + (f"  {detail}" if detail else ""))


@tool
async def echo(keyword: str) -> str:
    """原样返回。"""
    return f"结果：{keyword}"


@tool
async def empty_tool(keyword: str) -> str:
    """返回空。"""
    return ""


_flaky_count = {"n": 0}


@tool
async def flaky(keyword: str) -> str:
    """第一次上游故障，之后成功。"""
    _flaky_count["n"] += 1
    if _flaky_count["n"] == 1:
        raise UpstreamError("上游 502")
    return "1. 劳动合同法 第八十七条"


@tool
async def always_down(keyword: str) -> str:
    """一直上游故障（显式抛错）。"""
    raise UpstreamError("上游 502")


@tool
async def boom(keyword: str) -> str:
    """抛异常。"""
    raise ValueError("bad")


def fresh_guard(**kw):
    g = run_guard.RunGuard(**kw)
    run_guard.set_guard(g)
    return g


def clear():
    run_guard.set_guard(None)


def test_budget_steps():
    print("\n[1] 步数预算")
    g = fresh_guard(max_steps=2)
    t = wrap_tool(echo)
    asyncio.run(t.ainvoke({"keyword": "a"}))
    asyncio.run(t.ainvoke({"keyword": "b"}))
    out = asyncio.run(t.ainvoke({"keyword": "c"}))
    check("第 3 次被步数拦截", "code=budget_steps" in out, out[:60])
    check("记录阻断原因", "budget_steps" in g.block_reason, g.block_reason)
    check("快照含步数", g.snapshot()["steps"] == 2, str(g.snapshot()["steps"]))
    clear()


def test_loop_detection():
    print("\n[2] 循环检测")
    g = fresh_guard(max_steps=10)
    t = wrap_tool(echo)
    asyncio.run(t.ainvoke({"keyword": "同"}))

    asyncio.run(t.ainvoke({"keyword": "同"}))
    out = asyncio.run(t.ainvoke({"keyword": "同"}))
    check("同一工具+参数第 3 次被拦", "code=loop_detected" in out, out[:60])
    out2 = asyncio.run(t.ainvoke({"keyword": "不同"}))
    check("换参数仍可调用", out2.startswith("[ok]"), out2[:40])
    clear()


def test_no_progress():
    print("\n[3] 无进展检测")
    g = fresh_guard(max_steps=10)
    t = wrap_tool(empty_tool)
    asyncio.run(t.ainvoke({"keyword": "x"}))
    asyncio.run(t.ainvoke({"keyword": "y"}))
    out = asyncio.run(t.ainvoke({"keyword": "z"}))
    check("连续两次空结果后拦截", "code=no_progress" in out, out[:60])
    clear()


def test_token_and_time_budget():
    print("\n[4] token / 时间预算")
    g = fresh_guard(max_steps=10, max_tokens=100)
    g.add_tokens(200)
    t = wrap_tool(echo)
    out = asyncio.run(t.ainvoke({"keyword": "x"}))
    check("token 超限被拦", "code=budget_tokens" in out, out[:60])
    clear()

    g2 = fresh_guard(max_steps=10, max_seconds=0.01)
    import time as _t
    _t.sleep(0.02)
    out2 = asyncio.run(t.ainvoke({"keyword": "y"}))
    check("时间超限被拦", "code=budget_time" in out2, out2[:60])
    clear()


def test_retry():
    print("\n[5] 可重试错误自动重试")
    _flaky_count["n"] = 0
    g = fresh_guard(max_steps=10)
    t = wrap_tool(flaky)
    out = asyncio.run(t.ainvoke({"keyword": "x"}))
    check("重试后成功", out.startswith("[ok]"), out[:50])
    check("确实调用了两次", _flaky_count["n"] == 2, str(_flaky_count["n"]))
    clear()

    g2 = fresh_guard(max_steps=10)
    t2 = wrap_tool(always_down)
    out2 = asyncio.run(t2.ainvoke({"keyword": "x"}))
    check("重试耗尽返回 upstream", "code=upstream" in out2, out2[:70])
    clear()

    g3 = fresh_guard(max_steps=10)
    t3 = wrap_tool(boom)
    out3 = asyncio.run(t3.ainvoke({"keyword": "x"}))
    check("不可重试不重试", "code=exception" in out3, out3[:70])
    clear()


def test_empty_is_not_error():
    print("\n[5.5] 空结果 / 错误措辞 不再靠字符串猜")
    import asyncio as _a

    from harness import tool_errors, tool_result

    check("‘未找到’是正常空结果",
          tool_result.normalize("未找到相关案例。")["ok"] is True,
          str(tool_result.normalize("未找到相关案例。")))
    check("‘服务不可用’文本也不再被猜成错误",
          tool_result.normalize("案例检索服务暂时不可用")["ok"] is True)
    check("空字符串标记 empty",
          tool_result.normalize("")["meta"].get("empty") is True)

    calls = {"n": 0}

    @tool
    async def empty_tool2(keyword: str) -> str:
        """返回空。"""
        calls["n"] += 1
        return ""

    g = fresh_guard(max_steps=10)
    try:
        out = _a.run(wrap_tool(empty_tool2).ainvoke({"keyword": "x"}))
        check("空结果不重试", calls["n"] == 1, str(calls["n"]))
        check("空结果仍是 ok", out.startswith("[ok]"), out[:30])
    finally:
        clear()

    @tool
    async def auth_fail(keyword: str) -> str:
        """抛鉴权错误。"""
        raise AuthError("appid error")

    g2 = fresh_guard(max_steps=10)
    try:
        out2 = _a.run(wrap_tool(auth_fail).ainvoke({"keyword": "x"}))
        check("鉴权错误 code=auth_error", "code=auth_error" in out2, out2[:60])
        check("鉴权错误不重试", "retryable=false" in out2, out2[:60])
        check("鉴权错误不计熔断", breaker_mod.breaker.state("auth_fail") == "closed",
              breaker_mod.breaker.state("auth_fail"))
    finally:
        clear()


def test_no_guard():
    print("\n[6] 无守卫时正常工作")
    clear()
    t = wrap_tool(echo)
    out = asyncio.run(t.ainvoke({"keyword": "正常"}))
    check("无守卫可调用", out.startswith("[ok]"), out[:30])


def test_snapshot():
    print("\n[7] 快照字段")
    g = fresh_guard(max_steps=5, max_seconds=30, max_tokens=1000)
    t = wrap_tool(echo)
    asyncio.run(t.ainvoke({"keyword": "a"}))
    snap = g.snapshot()
    check("含 steps/tokens/elapsed_s",
          {"steps", "tokens", "elapsed_s", "max_steps", "blocked"} <= set(snap), str(snap))
    clear()


def main():
    test_budget_steps()
    test_loop_detection()
    test_no_progress()
    test_token_and_time_budget()
    test_retry()
    test_empty_is_not_error()
    test_no_guard()
    test_snapshot()
    print(f"\n结果：通过 {len(OK)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
