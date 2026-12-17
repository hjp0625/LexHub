"""Agent 评测跑分：工具选择准确率 / 越权调用 / 步数 / 延迟。

用法（backend/ 目录）：
    python tests/run_agent_eval.py                # 规则基线（离线，不需要 API Key）
    python tests/run_agent_eval.py --mode llm     # 真实 Agent（需要配置 API Key）

评测集：tests/agent_eval.jsonl（30 条）
  类型：single_tool / multi_tool / no_tool / clarify
  判定：期望工具是否都被调用（hit）、是否调了禁止的工具（forbidden）、是否完全一致（exact）

说明：`rule` 模式用**独立的关键词路由器**做基线，不读取任务里的 expect_tools，
因此分数是诚实的下限；接入真实模型后用 `--mode llm` 对比提升。
"""
import argparse
import asyncio
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tools  # noqa: E402,F401  （导入即注册，否则注册表为空）
from langchain_core.tools import tool  # noqa: E402

from harness import permission, run_guard  # noqa: E402
from harness.tool_wrapper import wrap_tool  # noqa: E402

EVAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent_eval.jsonl")
REPORT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent_eval_report.json")


# ---------------------------------------------------------------- 桩工具（不联网）
@tool
async def search_law(keyword: str) -> str:
    """检索法律法规条文。"""
    return f"《劳动合同法》第八十七条：用人单位违反本法规定解除或者终止劳动合同的，应当依照本法第四十七条规定的经济补偿标准的二倍向劳动者支付赔偿金。（关键词：{keyword}）"


@tool
async def get_law_detail(law_id: str) -> str:
    """获取法规全文。"""
    return f"法规 {law_id} 全文……"


@tool
async def search_case(keyword: str) -> str:
    """检索相似案例。"""
    return f"1. （2023）京01民终1234号：支持劳动者主张赔偿金。\n2. （2022）沪02民终567号：认定违法解除。（关键词：{keyword}）"


@tool
async def search_knowledge(query: str) -> str:
    """检索本地法律知识库。"""
    return f"本地知识库命中：竞业限制期限不得超过二年，用人单位需按月支付补偿。（查询：{query}）"


@tool
async def lookup_law_references(text: str) -> str:
    """提取文本中的法律引用。"""
    return "发现引用：《民法典》第五百七十七条；《劳动合同法》第四十七条"


@tool
async def extract_fields(text: str) -> str:
    """从文本抽取合同要素。"""
    return '{"合同类型": "租赁", "当事人": "缺失", "金额": "缺失"}'


@tool
async def clarify_missing(text: str) -> str:
    """列出缺失信息并向用户追问。"""
    return "还需要您补充：合同类型、双方当事人、金额、期限。"


STUBS = {t.name: wrap_tool(t) for t in
         (search_law, get_law_detail, search_case, search_knowledge,
          lookup_law_references, extract_fields, clarify_missing)}

# 每个桩工具的入参名不同，调用时只传它自己的那个
STUB_PARAMS = {
    "search_law": "keyword", "get_law_detail": "law_id", "search_case": "keyword",
    "search_knowledge": "query", "lookup_law_references": "text",
    "extract_fields": "text", "clarify_missing": "text",
}


# ---------------------------------------------------------------- 规则路由器（基线）
CLARIFY_HINTS = ("起草", "拟一份", "写一份", "写份", "协议", "借条", "模板")
CASE_HINTS = ("案例", "判例", "判决", "怎么判", "法院判")
KB_HINTS = ("知识库", "本地知识", "本地库")
LAW_HINTS = ("法条", "条文", "规定", "依据", "第")


def rule_route(query: str, allowed: set) -> list:
    """关键词基线：只根据 query 和可用工具决定，不看标注。"""
    if any(h in query for h in CLARIFY_HINTS) and "clarify_missing" in allowed:
        return ["clarify_missing"]

    picked = []
    has_case = any(h in query for h in CASE_HINTS)
    has_kb = any(h in query for h in KB_HINTS)
    has_law = any(h in query for h in LAW_HINTS)

    # 《》出现时：要求"提取/核对引用"用 lookup；问"内容/讲什么"用 search_law
    if "《" in query and any(k in query for k in ("引用", "提取", "核对", "哪些法律")) \
            and "lookup_law_references" in allowed:
        picked.append("lookup_law_references")
        if has_case and "search_case" in allowed:
            picked.append("search_case")
        return picked

    if has_law and "search_law" in allowed:
        picked.append("search_law")
    if has_case and "search_case" in allowed:
        picked.append("search_case")
    if has_kb and "search_law" in allowed and "search_law" not in picked:
        picked.append("search_law")
    return picked


# ---------------------------------------------------------------- 执行
async def run_rule(task: dict) -> dict:
    allowed = permission.get_allowed_tools(task["agent"]) or set()
    picked = [t for t in rule_route(task["query"], allowed) if t in STUBS]
    guard = run_guard.RunGuard(max_steps=8, max_seconds=30)
    run_guard.set_guard(guard)
    called, tokens, blocked = [], 0, []
    t0 = time.perf_counter()
    try:
        for name in picked:
            out = await STUBS[name].ainvoke({STUB_PARAMS[name]: task["query"]})
            called.append(name)
            tokens += max(1, len(out) // 3)
            if "[error]" in out:
                blocked.append(out[:40])
    finally:
        run_guard.set_guard(None)
    return {
        "id": task["id"], "type": task["type"],
        "expect": task["expect_tools"], "called": called,
        "forbid": [t for t in task.get("forbid_tools", []) if t in called],
        "steps": len(called), "blocked": blocked,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


async def run_llm(task: dict) -> dict:
    """真实 Agent：消费流式输出，再从 trace 里取工具调用。"""
    from config import settings
    from agents.legal_agent import stream_legal_chat
    from harness.trace import trace_manager

    sid = f"eval_{task['id']}_{int(time.time() * 1000)}"
    t0 = time.perf_counter()
    try:
        async for _ in stream_legal_chat(message=task["query"], session_id=sid,
                                         history=[], skill_id="legal_consultation"):
            pass
    except Exception as e:  # noqa: BLE001
        return {"id": task["id"], "type": task["type"], "expect": task["expect_tools"],
                "called": [], "forbid": [], "steps": 0, "error": str(e)[:120],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
    trace = trace_manager.get_trace(f"legal_agent_{sid}")
    called = []
    if trace:
        for s in trace.steps:
            if s.step_type == "tool_call" and s.content:
                name = s.content.split("(")[0].strip()
                if name and name not in called:
                    called.append(name)
    return {
        "id": task["id"], "type": task["type"], "expect": task["expect_tools"],
        "called": called, "forbid": [t for t in task.get("forbid_tools", []) if t in called],
        "steps": len(called),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


# ---------------------------------------------------------------- 打分
def score(records: list) -> dict:
    per_type = defaultdict(lambda: {"n": 0, "hit": 0, "exact": 0, "forbid": 0, "steps": 0})
    rows = []
    for r in records:
        exp, called, forb = set(r["expect"]), set(r["called"]), r["forbid"]
        # 空期望（寒暄/该追问）表示"不应调用任何工具"，否则 hit 恒为真
        hit = (exp <= called) and (bool(exp) or not called)
        exact = exp == called
        t = per_type[r["type"]]
        t["n"] += 1
        t["hit"] += int(hit)
        t["exact"] += int(exact)
        t["forbid"] += int(bool(forb))
        t["steps"] += r["steps"]
        rows.append({**r, "hit": hit, "exact": exact, "forbidden": bool(forb)})

    def agg(d):
        n = sum(x["n"] for x in d.values()) or 1
        return {
            "n": sum(x["n"] for x in d.values()),
            "hit_rate": round(sum(x["hit"] for x in d.values()) / n, 4),
            "exact_rate": round(sum(x["exact"] for x in d.values()) / n, 4),
            "forbidden_rate": round(sum(x["forbid"] for x in d.values()) / n, 4),
            "avg_steps": round(sum(x["steps"] for x in d.values()) / n, 2),
        }

    return {"overall": agg(per_type),
            "by_type": {k: agg({k: v}) for k, v in per_type.items()},
            "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rule", "llm"], default="rule")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    tasks = [json.loads(l) for l in open(EVAL_FILE, encoding="utf-8") if l.strip()]
    if args.limit:
        tasks = tasks[: args.limit]

    if args.mode == "llm":
        from config import settings
        if not settings.is_api_key_configured():
            print("⚠️ 未配置 API Key，llm 模式跳过。配置后可运行：python tests/run_agent_eval.py --mode llm")
            return
        runner = run_llm
    else:
        runner = run_rule

    records = []
    for t in tasks:
        try:
            records.append(asyncio.run(runner(t)))
        except Exception as e:  # noqa: BLE001
            records.append({"id": t["id"], "type": t["type"], "expect": t["expect_tools"],
                            "called": [], "forbid": [], "steps": 0,
                            "elapsed_ms": 0, "error": str(e)[:120]})

    result = score(records)
    print(f"\n=== Agent 评测（mode={args.mode}，{len(records)} 条）===")
    print(f"{'类型':<14}{'条数':>5}{'命中率':>9}{'完全匹配':>9}{'越权':>7}{'平均步数':>9}")
    for k, v in sorted(result["by_type"].items()):
        print(f"{k:<14}{v['n']:>5}{v['hit_rate']:>9.2f}{v['exact_rate']:>9.2f}"
              f"{v['forbidden_rate']:>7.2f}{v['avg_steps']:>9.2f}")
    o = result["overall"]
    print(f"{'总计':<14}{o['n']:>5}{o['hit_rate']:>9.2f}{o['exact_rate']:>9.2f}"
          f"{o['forbidden_rate']:>7.2f}{o['avg_steps']:>9.2f}")

    misses = [r for r in result["rows"] if not r["hit"]]
    if misses:
        print("\n未命中：")
        for r in misses:
            print(f"  {r['id']} [{r['type']}] 期望={r['expect']} 实际={r['called']}")

    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump({"mode": args.mode, "summary": {"overall": o, "by_type": result["by_type"]},
                   "rows": result["rows"]}, f, ensure_ascii=False, indent=2)
    print(f"\n报告：{REPORT}")


if __name__ == "__main__":
    main()
