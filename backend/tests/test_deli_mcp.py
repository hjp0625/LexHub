"""得理 MCP 接入测试（mock 掉网络，不消耗积分）。

    python tests/test_deli_mcp.py
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tools  # noqa: F401,E402  注册副作用
from harness import tool_errors, tool_service  # noqa: E402
from tools import deli_mcp, deli_tools  # noqa: E402

OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + (f"  {detail}" if detail else ""))


LAW_DATA = [{
    "id": "L1", "title": "生成式人工智能服务管理暂行办法(2023)",
    "content": "第一条 为了促进生成式人工智能健康发展和规范应用……",
    "publishDate": "2023-07-10", "timelinessName": "有效",
}]
CASE_DATA = [{
    "id": "C1", "title": "某公司与张某劳动争议案", "caseNumber": "（2023）京01民终1234号",
    "court": "北京市第一中级人民法院", "judgementDate": "2023-05-01",
    "cause": "劳动争议", "caseType": "民事案件", "content": "法院认为……",
}]


def test_available():
    print("\n[1] 凭据")
    orig = deli_mcp._api_key
    deli_mcp._api_key = lambda: ""
    try:
        check("无 Key 时 unavailable", deli_mcp.available() is False)
        try:
            asyncio.run(deli_mcp.call_tool("law-list", {"query": "x"}))
            check("无 Key 调用应报错", False)
        except tool_errors.AuthError as e:
            check("无 Key 抛 AuthError", True, str(e)[:40])
    finally:
        deli_mcp._api_key = orig


def test_law_mapping():
    print("\n[2] law-list 映射 + 全文缓存")
    orig = deli_mcp.call_tool

    async def fake(tool, req, **kw):
        return LAW_DATA if tool == "law-list" else CASE_DATA

    deli_mcp.call_tool = fake
    deli_tools._LAW_CACHE.clear()
    try:
        items = asyncio.run(deli_tools.deli_law_search_items("生成式人工智能", 3))
        check("返回 1 条", len(items) == 1, str(len(items)))
        it = items[0]
        check("法名去掉年份后缀", it["law"] == "生成式人工智能服务管理暂行办法", it["law"])
        check("保留 law_id", it["law_id"] == "L1", it["law_id"])
        check("source=external", it["source"] == "external", it["source"])
        check("写入全文缓存", "L1" in deli_tools._LAW_CACHE, str(list(deli_tools._LAW_CACHE)))

        d = asyncio.run(tool_service.invoke("get_law_detail", {"law_id": "L1"},
                                           agent_id="legal_agent"))
        check("详情从缓存命中", d.status == "ok" and d.items, d.status)
        check("详情含全文", "第一条" in d.items[0]["text"], d.items[0]["text"][:30])
    finally:
        deli_mcp.call_tool = orig


def test_case_mapping():
    print("\n[3] case-list 映射")
    orig = deli_mcp.call_tool

    async def fake(tool, req, **kw):
        return CASE_DATA

    deli_mcp.call_tool = fake
    try:
        out = asyncio.run(deli_tools.search_case.coroutine("拖欠工资"))
        check("返回结构化 items", isinstance(out, dict) and len(out["items"]) == 1, str(type(out)))
        it = out["items"][0]
        check("案号进 article_no", "京01民终" in it["article_no"], it["article_no"])
        check("含法院/案由", "北京市第一中级人民法院" in it["text"], it["text"][:40])
        check("source=external", it["source"] == "external")

        via = asyncio.run(tool_service.invoke("search_case", {"keyword": "拖欠工资"},
                                              agent_id="legal_agent"))
        check("服务层拿到案例", via.status == "ok" and len(via.items) == 1, via.status)
    finally:
        deli_mcp.call_tool = orig


def test_error_mapping():
    print("\n[4] 错误映射")
    orig = deli_mcp.call_tool

    async def boom(tool, req, **kw):
        raise tool_errors.UpstreamError("得理 502")

    deli_mcp.call_tool = boom
    try:
        out = asyncio.run(tool_service.invoke("search_case", {"keyword": "x"},
                                              agent_id="legal_agent", max_attempts=1))
        check("上游错误 → status=error", out.status == "error", out.status)
        check("code=upstream", (out.error or {}).get("code") == "upstream", str(out.error))
    finally:
        deli_mcp.call_tool = orig


def main():
    test_available()
    test_law_mapping()
    test_case_mapping()
    test_error_mapping()
    print(f"\n结果：通过 {len(OK)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
