"""拒答策略测试：证据充分 / 核验不足 / 检索为空 / 未检索。

    python tests/test_abstain.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harness import abstain  # noqa: E402
from harness.tool_service import ToolOutcome  # noqa: E402

OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + (f"  {detail}" if detail else ""))


NEED = {"needs_retrieval": True, "kind": "legal"}
NO_NEED = {"needs_retrieval": False, "kind": "chitchat"}


def cites(n, verified):
    return [{"law": f"法{i}", "article_no": f"第{i}条", "verified": v}
            for i, v in enumerate([True] * verified + [False] * (n - verified))]


def test_levels():
    print("\n[1] 判定等级")
    d0 = abstain.evaluate([], NO_NEED, had_retrieval=False)
    check("寒暄 → none", d0.level == "none", d0.level)

    d1 = abstain.evaluate([], NEED, had_retrieval=True)
    check("回答后检索为空 → warn（不追加整段拒答）", d1.level == "warn", d1.level)
    check("提示不再出现整段拒答", "无法给出有法条依据的结论" not in d1.message, d1.message[:40])

    d2 = abstain.evaluate([], NEED, had_retrieval=False)
    check("没触发检索 → warn", d2.level == "warn", d2.level)

    d3 = abstain.evaluate(cites(3, 3), NEED, had_retrieval=True, top_score=0.8)
    check("全部核验 → none", d3.level == "none", d3.level)

    d4 = abstain.evaluate(cites(3, 0), NEED, had_retrieval=True, top_score=0.8)
    check("核验率为 0 → warn", d4.level == "warn", d4.level)
    check("warn 带提示", "未能在本地法条库中核验" in d4.message, d4.message[:40])

    d5 = abstain.evaluate(cites(3, 3), NEED, had_retrieval=True, top_score=0.2)
    check("分数过低 → warn", d5.level == "warn", d5.level)


def test_metrics():
    print("\n[2] 指标")
    d = abstain.evaluate(cites(4, 1), NEED, had_retrieval=True, top_score=0.6)
    m = d.metrics
    check("citations=4", m["citations"] == 4, str(m))
    check("verified=1", m["verified"] == 1, str(m))
    check("ratio=0.25", m["verified_ratio"] == 0.25, str(m))


def test_early_refuse():
    print("\n[3] 回答前拒答")
    empty = ToolOutcome("search_law", "empty", items=[])
    d = abstain.early_refuse(NEED, empty)
    check("预检索为空 → refuse", d is not None and d.level == "refuse", str(d))

    ok = ToolOutcome("search_law", "ok", items=[{"law": "X", "article_no": "第一条"}])
    check("预检索有结果 → 不拒答", abstain.early_refuse(NEED, ok) is None)

    check("非检索问题不拒答", abstain.early_refuse(NO_NEED, empty) is None)
    check("没有预检索不拒答", abstain.early_refuse(NEED, None) is None)


def main():
    test_levels()
    test_metrics()
    test_early_refuse()
    print(f"\n结果：通过 {len(OK)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
