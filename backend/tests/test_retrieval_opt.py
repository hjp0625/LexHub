"""检索优化测试：并行、缓存、案例按需触发。

    python tests/test_retrieval_opt.py
"""
import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tools  # noqa: F401,E402
from harness import tool_service  # noqa: E402
from harness.tool_service import ToolOutcome  # noqa: E402
from tools import deli_cache  # noqa: E402
from utils import law_utils  # noqa: E402

OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + (f"  {detail}" if detail else ""))


def test_cache():
    print("\n[1] 结果缓存")
    deli_cache.clear()
    deli_cache.reset_stats()
    check("未命中返回 None", deli_cache.get("law-list", {"query": "a"}) is None)
    deli_cache.set("law-list", {"query": "a"}, [{"law": "X"}])
    check("命中返回数据", deli_cache.get("law-list", {"query": "a"}) == [{"law": "X"}])
    check("key 与参数顺序无关",
          deli_cache.make_key("t", {"a": 1, "b": 2}) == deli_cache.make_key("t", {"b": 2, "a": 1}))
    deli_cache.set("law-list", {"query": "expired"}, [{"x": 1}], ttl=-1)
    check("过期返回 None", deli_cache.get("law-list", {"query": "expired"}) is None)

    big = [{"text": "x" * (deli_cache.MAX_VALUE_BYTES + 100)}]
    ok = deli_cache.set("law-list", {"query": "big"}, big)
    check("超大结果不缓存", ok is False and deli_cache.get("law-list", {"query": "big"}) is None)
    check("空结果不缓存", deli_cache.set("law-list", {"query": "empty"}, []) is False)

    s = deli_cache.stats()
    check("命中统计", s["hits"] >= 1, str(s))
    deli_cache.clear()


def _fake_invoke_factory(state, delay=0.15):
    async def fake(tool_name, args, **kwargs):
        state["calls"].append(tool_name)
        state["concurrent"] += 1
        state["max_concurrent"] = max(state["max_concurrent"], state["concurrent"])
        await asyncio.sleep(delay)
        state["concurrent"] -= 1
        if tool_name == "search_law":
            items = [{"law": "劳动合同法", "article_no": "第八十七条",
                      "text": "违法解除应赔偿", "source": "local", "law_id": ""}]
            return ToolOutcome(tool_name, "ok", items=items, source="local")
        if tool_name == "search_case":
            items = [{"law": "某案", "article_no": "（2023）京01民终1号",
                      "text": "判决", "source": "external"}]
            return ToolOutcome(tool_name, "ok", items=items, source="external")
        if tool_name == "get_law_detail":
            return ToolOutcome(tool_name, "ok",
                               items=[{"law": "X", "article_no": "", "text": "全文"}], source="external")
        return ToolOutcome(tool_name, "empty")
    return fake


def _run(text, case_mode=None):
    state = {"calls": [], "concurrent": 0, "max_concurrent": 0}
    orig = tool_service.invoke
    tool_service.invoke = _fake_invoke_factory(state)
    t0 = time.perf_counter()
    try:
        ctx, meta = asyncio.run(law_utils.search_relevant_legal_info(
            text, return_meta=True, case_mode=case_mode))
    finally:
        tool_service.invoke = orig
    return ctx, meta, state, time.perf_counter() - t0


def test_parallel():
    print("\n[2] 并行检索")
    text = "租赁期限一年，月租金3000元。押金3000元。"
    ctx, meta, state, elapsed = _run(text)     # 默认两个关键词
    check("两个法规关键词都查了", state["calls"].count("search_law") == 2, str(state["calls"]))
    check("确实并发（max_concurrent>=2）", state["max_concurrent"] >= 2, str(state["max_concurrent"]))
    check("总耗时 < 串行（3×0.15s=0.45s）", elapsed < 0.40, f"{elapsed:.2f}s")


def test_case_on_demand():
    print("\n[3] 案例按需触发")
    plain = "租赁期限一年，月租金3000元。押金3000元。"
    _, meta1, st1, _ = _run(plain)
    check("普通合同不查案例", meta1["case_searched"] is False and "search_case" not in st1["calls"],
          str(st1["calls"]))

    dispute = "因押金退还发生纠纷，乙方起诉到法院。"
    _, meta2, st2, _ = _run(dispute)
    check("争议类问题查案例", meta2["case_searched"] is True and "search_case" in st2["calls"],
          str(st2["calls"]))

    _, meta3, st3, _ = _run(dispute, case_mode="never")
    check("never 模式不查", meta3["case_searched"] is False and "search_case" not in st3["calls"])

    _, meta4, st4, _ = _run(plain, case_mode="always")
    check("always 模式必查", meta4["case_searched"] is True and "search_case" in st4["calls"])

    check("案例与法规并行", st2["max_concurrent"] >= 2, str(st2["max_concurrent"]))


def main():
    test_cache()
    test_parallel()
    test_case_on_demand()
    print(f"\n结果：通过 {len(OK)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
