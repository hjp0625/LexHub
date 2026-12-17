"""意图识别与预检索策略测试。

    python tests/test_intent.py
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harness import intent  # noqa: E402

OK, FAIL = [], []
ALLOWED = {"search_law", "search_case", "get_law_detail", "lookup_law_references"}


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + (f"  {detail}" if detail else ""))


def test_classify():
    print("\n[1] 意图分类")
    cases = [
        ("公司把我辞退了，只给一个月工资，这样合法吗", True, "legal"),
        ("房东不退押金怎么办", True, "legal"),
        ("在工地上摔伤了，算不算工伤", True, "legal"),
        ("老板拖欠我三个月工资", True, "legal"),
        ("上班路上被车撞了，算交通事故吗", True, "legal"),
        ("你好", False, "chitchat"),
        ("谢谢，辛苦了", False, "chitchat"),
        ("你能做什么", False, "chitchat"),
        ("今天天气怎么样", False, "chitchat"),
        ("1+1等于几", False, "chitchat"),
        ("帮我起草一份合同", False, "clarify"),
        ("帮忙拟一份租赁合同", False, "clarify"),
    ]
    for text, need, kind in cases:
        r = intent.classify(text)
        check(f"{text[:18]} → {kind}", r["needs_retrieval"] == need and r["kind"] == kind,
              f"{r['needs_retrieval']}/{r['kind']}")


def test_preretrieve_policy():
    print("\n[2] 预检索策略（只代查口语化、没明说要查的）")
    colloquial = "公司把我辞退了，只给一个月工资，这样合法吗"
    r1 = intent.classify(colloquial)
    check("口语化法律问题 → 预检索", intent.should_preretrieve(r1, ALLOWED, colloquial) is True)

    explicit = "《民法典》第五百七十七条讲什么"
    r2 = intent.classify(explicit)
    check("显式条号 → 不代查", intent.should_preretrieve(r2, ALLOWED, explicit) is False)

    case_q = "法院一般怎么判拖欠工资的案子"
    r3 = intent.classify(case_q)
    check("问判例 → 预检索", intent.should_preretrieve(r3, ALLOWED, case_q) is True)
    check("问判例 → 选 search_case", intent.preretrieval_tool(r3, ALLOWED, case_q) == "search_case",
          intent.preretrieval_tool(r3, ALLOWED, case_q))

    check("普通法律问题 → search_law",
          intent.preretrieval_tool(r1, ALLOWED, colloquial) == "search_law")

    chitchat = intent.classify("你好")
    check("寒暄 → 不预检索", intent.should_preretrieve(chitchat, ALLOWED, "你好") is False)

    check("无 search_law 权限 → 不代查",
          intent.should_preretrieve(r1, {"search_case"}, colloquial) is False)


def test_no_false_positive():
    print("\n[3] 不误伤")
    neutral = ["帮我总结一下这段文字", "这个怎么办"]
    for t in neutral:
        r = intent.classify(t)
        check(f"{t} 不强制预检索", intent.should_preretrieve(r, ALLOWED, t) is False,
              f"{r['kind']}/{r['needs_retrieval']}")




def test_llm_fallback():
    print("\n[4] LLM 分类：短路 / 兜底")
    calls = {"n": 0}
    orig = intent._llm_classify

    async def fake_llm(msg):
        calls["n"] += 1
        return {"needs_retrieval": True, "kind": "legal", "tool": "search_law",
                "confidence": 0.8, "reason": "fake", "source": "llm"}

    intent._llm_classify = fake_llm
    try:
        # 规则有把握的类型不应调用 LLM
        r1 = asyncio.run(intent.classify_async("你好"))
        check("寒暄短路，不调 LLM", r1["kind"] == "chitchat" and calls["n"] == 0, str(calls["n"]))

        r2 = asyncio.run(intent.classify_async("公司把我辞退了怎么办"))
        check("法律问题短路，不调 LLM", r2["needs_retrieval"] and calls["n"] == 0, str(calls["n"]))

        r3 = asyncio.run(intent.classify_async("帮我起草一份合同"))
        check("起草类短路，不调 LLM", r3["kind"] == "clarify" and calls["n"] == 0, str(calls["n"]))

        # 规则判不出来 → 交给 LLM
        r4 = asyncio.run(intent.classify_async("我朋友遇到点事，想问问"))
        check("模糊问题走 LLM", calls["n"] == 1 and r4["source"] == "llm", f"{calls['n']}/{r4['source']}")
        check("LLM 结果被采纳", r4["needs_retrieval"] is True and r4["tool"] == "search_law", str(r4))

        # LLM 失败 → 回落规则
        async def boom(msg):
            calls["n"] += 1
            return None

        intent._llm_classify = boom
        r5 = asyncio.run(intent.classify_async("我朋友遇到点事，想问问"))
        check("LLM 失败回落规则", r5["source"] == "rule", r5["source"])

        # 显式关闭
        calls["n"] = 0
        r6 = asyncio.run(intent.classify_async("我朋友遇到点事，想问问", use_llm=False))
        check("use_llm=False 不调用", calls["n"] == 0 and r6["source"] == "rule", str(calls["n"]))
    finally:
        intent._llm_classify = orig


def main():
    test_classify()
    test_preretrieve_policy()
    test_no_false_positive()
    test_llm_fallback()
    print(f"\n结果：通过 {len(OK)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
