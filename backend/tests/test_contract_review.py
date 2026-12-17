"""协作审查的降级可见性测试（mock 掉 LLM/检索，不产生真实调用）。

    python tests/test_contract_review.py
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tools  # noqa: F401,E402
from workflows import contract_review as cr  # noqa: E402

OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + (f"  {detail}" if detail else ""))


TEXT = "甲方：张某。乙方：李某。租赁期限一年，月租金3000元，押金3000元。"


def _patch(monkeypatch_dict):
    """临时替换模块属性，返回恢复函数。"""
    saved = {k: getattr(cr, k) for k in monkeypatch_dict}
    for k, v in monkeypatch_dict.items():
        setattr(cr, k, v)

    def restore():
        for k, v in saved.items():
            setattr(cr, k, v)
    return restore


async def _plan_ok(text, rec=None):
    return {"contract_type": "租赁合同", "complexity": "simple",
            "review_dimensions": ["completeness", "compliance", "risk"],
            "plan_degraded": False, "plan_reason": ""}


async def _plan_fail(text, rec=None):
    return {"contract_type": "通用合同", "complexity": "simple",
            "review_dimensions": ["completeness", "risk"],
            "plan_degraded": True, "plan_reason": "Planner失败：TimeoutError，使用默认维度"}


def _ok(dim, score):
    async def fn(text, ctype, ctx, rec=None):
        return {"dimension": dim, _score_key(dim): score, "degraded": False,
                "degraded_reason": "",
                **({"missing_clauses": []} if dim == "completeness" else {}),
                **({"compliance_issues": []} if dim == "compliance" else {}),
                **({"risk_items": []} if dim == "risk" else {})}
    return fn


def _fail(dim):
    async def fn(text, ctype, ctx, rec=None):
        raise TimeoutError("LLM 超时")
    return fn


def _score_key(dim):
    return {"completeness": "completeness_score", "compliance": "compliance_score",
            "risk": "risk_score"}[dim]


async def _agg_ok(ctype, cx, c, comp, risk, failed_dimensions=None, rec=None):
    return {"risk_items": [], "missing_clauses": [], "summary": "ok", "score": 80,
            "dimension_scores": {}, "aggregation": "llm", "degraded": False,
            "degraded_reason": ""}


async def _agg_fail(ctype, cx, c, comp, risk, failed_dimensions=None, rec=None):
    return {"risk_items": [], "missing_clauses": [], "summary": "规则汇总",
            "score": None, "dimension_scores": {}, "aggregation": "rule",
            "degraded": True, "degraded_reason": "Reviewer失败：TimeoutError，使用规则汇总"}


def _ctx(chars=1200):
    async def fn(text, **kw):
        meta = {"chars": chars, "sources": ["local"] if chars else [],
                "degraded": chars == 0,
                "reason": "" if chars else "未检索到法规/案例（本地与外部均无结果）"}
        return ("法规上下文" * 100, meta) if kw.get("return_meta") else ("法规上下文" * 100)
    return fn


def run_case(plan, execs, agg, ctx):
    restore = _patch({"plan_review": plan,
                      "execute_completeness_review": execs[0],
                      "execute_compliance_review": execs[1],
                      "execute_risk_review": execs[2],
                      "aggregate_review": agg,
                      "search_relevant_legal_info": ctx})
    try:
        return asyncio.run(cr.collaborative_review(TEXT))
    finally:
        restore()


def test_all_ok():
    print("\n[1] 全部成功")
    r = run_case(_plan_ok, (_ok("completeness", 60), _ok("compliance", 80), _ok("risk", 70)),
                 _agg_ok, _ctx())
    check("degraded=False", r["degraded"] is False, str(r["degraded"]))
    check("failed_dimensions 空", r["failed_dimensions"] == [], str(r["failed_dimensions"]))
    check("score 用模型分", r["score"] == 80, str(r["score"]))
    check("三个维度分都在", all(isinstance(v, (int, float)) for v in r["dimension_scores"].values()),
          str(r["dimension_scores"]))
    check("evidence 有字符数", r["evidence"]["chars"] > 0, str(r["evidence"]))
    check("无用户提示", r["user_notice"] == "", r["user_notice"])
    agents = (r.get("usage") or {}).get("agents") or {}
    check("usage 有 planner", "planner" in agents, str(list(agents)))
    check("usage 有 3 个 executor",
          sum(1 for k in agents if k.startswith("executor:")) == 3, str(list(agents)))
    check("usage 有 reviewer", "reviewer" in agents, str(list(agents)))
    check("skipped 为空", r["skipped_dimensions"] == [], str(r["skipped_dimensions"]))


def test_one_executor_fails():
    print("\n[2] 单维度失败")
    r = run_case(_plan_ok, (_ok("completeness", 60), _ok("compliance", 80), _fail("risk")),
                 _agg_ok, _ctx())
    check("degraded=True", r["degraded"] is True)
    check("failed=[risk]", r["failed_dimensions"] == ["risk"], str(r["failed_dimensions"]))
    check("risk 分为 None", r["dimension_scores"]["risk"] is None, str(r["dimension_scores"]))
    check("总分按成功维度加权", r["score"] == round((60 * 0.3 + 80 * 0.4) / 0.7), str(r["score"]))
    check("提示含风险维度", "风险" in r["user_notice"], r["user_notice"])
    agents = (r.get("usage") or {}).get("agents") or {}
    check("失败 span 标记 error", agents.get("executor:risk", {}).get("status") == "error",
          str(agents.get("executor:risk")))


def test_plan_degraded():
    print("\n[3] 规划降级")
    r = run_case(_plan_fail, (_ok("completeness", 60), _ok("compliance", 0), _ok("risk", 70)),
                 _agg_ok, _ctx())
    check("plan 降级标记", r["degraded"] is True)
    check("reasons 含 planner", "planner" in r["degraded_reasons"], str(r["degraded_reasons"]))
    check("提示含规划", "规划" in r["user_notice"], r["user_notice"])
    check("skipped 含合规性", r["skipped_dimensions"] == ["compliance"],
          str(r["skipped_dimensions"]))


def test_empty_evidence():
    print("\n[4] 证据为空")
    r = run_case(_plan_ok, (_ok("completeness", 60), _ok("compliance", 80), _ok("risk", 70)),
                 _agg_ok, _ctx(chars=0))
    check("evidence.degraded=True", r["evidence"]["degraded"] is True)
    check("提示含法规依据", "法规/案例" in r["user_notice"] or "依据" in r["user_notice"],
          r["user_notice"])
    check("degraded=True", r["degraded"] is True)


def test_reviewer_fails():
    print("\n[5] 汇总降级")
    r = run_case(_plan_ok, (_ok("completeness", 60), _ok("compliance", 80), _ok("risk", 70)),
                 _agg_fail, _ctx())
    check("aggregation=rule", r["aggregation"] == "rule", r["aggregation"])
    check("score 重算", isinstance(r["score"], (int, float)), str(r["score"]))
    check("提示含汇总", "汇总" in r["user_notice"], r["user_notice"])


def test_stats():
    print("\n[6] 降级指标")
    s = cr.review_stats()
    check("有运行次数", s["runs"] >= 4, str(s))
    check("有降级次数", s["degraded_runs"] >= 3, str(s))
    check("有失败维度统计", "risk" in s["failed_dimensions"], str(s))


def main():
    test_all_ok()
    test_one_executor_fails()
    test_plan_degraded()
    test_empty_evidence()
    test_reviewer_fails()
    test_stats()
    print(f"\n结果：通过 {len(OK)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
