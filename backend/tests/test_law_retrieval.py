"""本地优先检索测试：阈值判定、外部补充、去重、异常降级。

    python tests/test_law_retrieval.py
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tools  # noqa: F401,E402  注册副作用
from tools import deli_tools, law_retrieval  # noqa: E402

OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + (f"  {detail}" if detail else ""))


def item(law, art, score, text="正文", source="local"):
    return {"law": law, "article_no": art, "score": score, "text": text,
            "law_id": "x", "source": source}


def test_need_external():
    print("\n[1] 阈值判定")
    check("空结果要补外部", law_retrieval.need_external([]) is True)
    check("命中太少要补", law_retrieval.need_external([item("A", "1", 0.9)]) is True)
    full = [item("A", "1", 0.9), item("B", "2", 0.8), item("C", "3", 0.7)]
    check("命中足够且分数高 → 不补", law_retrieval.need_external(full) is False)
    low = [item("A", "1", 0.2), item("B", "2", 0.1), item("C", "3", 0.05)]
    check("分数太低 → 补", law_retrieval.need_external(low) is True)


def test_local_only():
    print("\n[2] 本地足够：不调外部")
    called = {"n": 0}
    orig_local, orig_ext = law_retrieval.local_hits, deli_tools.deli_law_search_items

    def fake_local(q, top_k=5):
        return [{"id": "1", "text": "条文A", "score": 0.8,
                 "metadata": {"law": "劳动合同法", "article_no": "第八十七条"}},
                {"id": "2", "text": "条文B", "score": 0.7,
                 "metadata": {"law": "劳动法", "article_no": "第三条"}},
                {"id": "3", "text": "条文C", "score": 0.6,
                 "metadata": {"law": "民法典", "article_no": "第一条"}}]

    async def fake_ext(q, top_k=5):
        called["n"] += 1
        return []

    law_retrieval.local_hits = fake_local
    deli_tools.deli_law_search_items = fake_ext
    try:
        r = asyncio.run(law_retrieval.retrieve_law("x"))
        check("source=local", r["meta"]["source"] == "local", r["meta"]["source"])
        check("未调用外部", called["n"] == 0, str(called["n"]))
        check("返回 3 条", len(r["items"]) == 3, str(len(r["items"])))
    finally:
        law_retrieval.local_hits, deli_tools.deli_law_search_items = orig_local, orig_ext


def test_fallback_external():
    print("\n[3] 本地不足：补外部并合并去重")
    orig_local, orig_ext = law_retrieval.local_hits, deli_tools.deli_law_search_items

    def fake_local(q, top_k=5):
        return [{"id": "1", "text": "条文A", "score": 0.3,
                 "metadata": {"law": "劳动合同法", "article_no": "第八十七条"}}]

    async def fake_ext(q, top_k=5):
        return [{"law": "劳动合同法", "article_no": "第八十七条", "text": "条文A",
                 "score": 0.0, "law_id": "d1", "source": "external"},
                {"law": "劳动合同法", "article_no": "第四十七条", "text": "条文D",
                 "score": 0.0, "law_id": "d2", "source": "external"}]

    law_retrieval.local_hits = fake_local
    deli_tools.deli_law_search_items = fake_ext
    try:
        r = asyncio.run(law_retrieval.retrieve_law("x"))
        check("source=local+external", r["meta"]["source"] == "local+external", r["meta"]["source"])
        check("外部被调用", r["meta"]["external"] == 2, str(r["meta"]["external"]))
        check("重复条被去掉", len(r["items"]) == 2, str(len(r["items"])))
        check("本地排在前", r["items"][0]["source"] == "local", r["items"][0]["source"])
        text = law_retrieval.render(r)
        check("渲染含来源", "local+external" in text or "本地" in text, text[:60])
    finally:
        law_retrieval.local_hits, deli_tools.deli_law_search_items = orig_local, orig_ext


def test_external_error():
    print("\n[4] 外部异常：不崩，降级为本地")
    orig_local, orig_ext = law_retrieval.local_hits, deli_tools.deli_law_search_items

    def fake_local(q, top_k=5):
        return [{"id": "1", "text": "条文A", "score": 0.2,
                 "metadata": {"law": "劳动合同法", "article_no": "第八十七条"}}]

    async def boom(q, top_k=5):
        raise deli_tools.DeliAuthError("appid error")

    law_retrieval.local_hits = fake_local
    deli_tools.deli_law_search_items = boom
    try:
        r = asyncio.run(law_retrieval.retrieve_law("x"))
        check("source=local", r["meta"]["source"] == "local", r["meta"]["source"])
        check("记录了外部错误", "DeliAuthError" in r["meta"]["external_error"],
              r["meta"]["external_error"][:40])
        check("有兜底结果", len(r["items"]) == 1, str(len(r["items"])))
    finally:
        law_retrieval.local_hits, deli_tools.deli_law_search_items = orig_local, orig_ext


def test_tool_exposed():
    print("\n[5] 工具暴露")
    from harness.registry import registry

    names = registry.list_tools_for_agent("legal_agent")
    check("有 search_law", "search_law" in names, str(names))
    check("已无 search_knowledge", "search_knowledge" not in names, str(names))
    # search_knowledge 仍注册（兼容旧调用），但不再暴露给 Agent
    check("注册表 7 个、暴露 4 个",
          len(registry.list_tool_names()) == 7 and len(names) == 4,
          f"{len(registry.list_tool_names())}/{len(names)}")


def main():
    test_need_external()
    test_local_only()
    test_fallback_external()
    test_external_error()
    test_tool_exposed()
    print(f"\n结果：通过 {len(OK)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
