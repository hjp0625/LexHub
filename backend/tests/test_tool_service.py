"""统一工具执行服务测试：结构化结果、空结果、错误、权限、引用收集。

    python tests/test_tool_service.py
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.tools import tool  # noqa: E402

from harness import citation, permission, tool_access, tool_errors, tool_service  # noqa: E402

OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + (f"  {detail}" if detail else ""))


@tool
async def fake_law(keyword: str) -> dict:
    """假法条检索。"""
    return {"items": [{"law": "劳动合同法", "article_no": "第八十七条",
                       "text": "违法解除应支付二倍赔偿金。", "score": 0.8,
                       "law_id": "L1", "source": "local"}],
            "source": "local"}


@tool
async def fake_empty(keyword: str) -> dict:
    """假空结果。"""
    return {"items": [], "source": "local"}


@tool
async def fake_err(keyword: str) -> dict:
    """假上游错误。"""
    raise tool_errors.UpstreamError("上游 502")


@tool
def fake_sync(keyword: str) -> dict:
    """假同步工具。"""
    return {"items": [{"law": "民法典", "article_no": "第一条", "text": "同步结果",
                       "source": "local"}], "source": "local"}


def test_structured_results():
    print("\n[1] 结构化结果")
    out = asyncio.run(tool_service.invoke("fake_law", {"keyword": "x"}, original=fake_law))
    check("status=ok", out.status == "ok", out.status)
    check("items 保留结构", out.items and out.items[0]["article_no"] == "第八十七条", str(out.items[:1]))
    check("source=local", out.source == "local", out.source)
    check("渲染含条目与来源", "第八十七条" in out.to_text() and "local" in out.to_text(),
          out.to_text()[:60])

    empty = asyncio.run(tool_service.invoke("fake_empty", {"keyword": "x"}, original=fake_empty))
    check("空结果 status=empty", empty.status == "empty", empty.status)
    check("空结果不是错误", empty.ok is True)
    check("空结果渲染为 ok", empty.to_text().startswith("[ok]"), empty.to_text()[:30])


def test_errors():
    print("\n[2] 错误类型")
    err = asyncio.run(tool_service.invoke("fake_err", {"keyword": "x"}, original=fake_err,
                                          max_attempts=1))
    check("status=error", err.status == "error", err.status)
    check("code=upstream", (err.error or {}).get("code") == "upstream", str(err.error))
    check("错误渲染带 code", "code=upstream" in err.to_text(), err.to_text()[:50])


def test_permission():
    print("\n[3] 权限")
    out = asyncio.run(tool_service.invoke("fake_law", {"keyword": "x"},
                                          agent_id="legal_agent", original=fake_law))
    # legal_agent 的白名单里没有 fake_law
    check("白名单外被拒", out.status == "error" and out.error["code"] == "permission_denied",
          str(out.error))

    token = tool_access.set_agent("legal_agent")
    try:
        out2 = asyncio.run(tool_service.invoke("fake_law", {"keyword": "x"}, original=fake_law))
    finally:
        tool_access.reset(token)
    check("contextvar 身份也生效", out2.status == "error", out2.status)


def test_citations():
    print("\n[4] 引用收集")

    async def run():
        citation.reset()
        out = await tool_service.invoke("fake_law", {"keyword": "x"}, original=fake_law)
        cites = citation.raw()
        return out, cites

    out, cites = asyncio.run(run())
    check("服务自动记录引用", len(cites) == 1, str(len(cites)))
    check("引用含法名/条号", cites[0]["law"] == "劳动合同法" and cites[0]["article_no"] == "第八十七条",
          str(cites[0]))

    # 去重
    async def run_dup():
        citation.reset()
        await tool_service.invoke("fake_law", {"keyword": "a"}, original=fake_law)
        await tool_service.invoke("fake_law", {"keyword": "b"}, original=fake_law)
        return citation.raw()

    check("相同法条去重", len(asyncio.run(run_dup())) == 1, str(len(asyncio.run(run_dup()))))


def test_sync_tool():
    print("\n[5] 同步工具")
    out = tool_service.invoke_sync("fake_sync", {"keyword": "x"}, original=fake_sync)
    check("同步工具可执行", out.status == "ok" and out.items, str(out.status))


def main():
    test_structured_results()
    test_errors()
    test_permission()
    test_citations()
    test_sync_tool()
    print(f"\n结果：通过 {len(OK)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
