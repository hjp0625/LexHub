import json
from typing import Dict, List, TypedDict, Optional
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config import settings
from utils.law_utils import parse_json_result, search_relevant_legal_info
from tools.deli_tools import search_law, get_law_detail, search_case
from harness.trace import trace_manager
from harness import tool_access
from harness.spans import ainvoke_with_usage, span, summarize


# 各维度权重（用于"部分维度失败"时重新加权算总分）
_WEIGHTS = {"completeness": 0.3, "compliance": 0.4, "risk": 0.3}
_DIM_LABELS = {"completeness": "完整性", "compliance": "合规性", "risk": "风险"}
_SCORE_KEYS = {"completeness": "completeness_score",
               "compliance": "compliance_score", "risk": "risk_score"}

# 进程级降级指标（供接口/测试读取）
_STATS = {"runs": 0, "degraded_runs": 0, "empty_evidence": 0,
          "failed_dimensions": {}, "total_tokens": 0}


def _weighted_score(dimension_scores: dict):
    avail = {k: v for k, v in (dimension_scores or {}).items()
             if isinstance(v, (int, float))}
    if not avail:
        return None
    wsum = sum(_WEIGHTS.get(k, 1.0) for k in avail)
    return round(sum(v * _WEIGHTS.get(k, 1.0) for k, v in avail.items()) / wsum)


def _bump_stats(failed_dimensions, evidence, degraded: bool = False, tokens: int = 0):
    _STATS["runs"] += 1
    _STATS["total_tokens"] += int(tokens or 0)
    if degraded or failed_dimensions or (evidence or {}).get("degraded"):
        _STATS["degraded_runs"] += 1
    if (evidence or {}).get("degraded"):
        _STATS["empty_evidence"] += 1
    for d in failed_dimensions:
        _STATS["failed_dimensions"][d] = _STATS["failed_dimensions"].get(d, 0) + 1
    return {"runs": _STATS["runs"], "degraded_runs": _STATS["degraded_runs"],
            "empty_evidence": _STATS["empty_evidence"],
            "failed_dimensions": dict(_STATS["failed_dimensions"]),
            "total_tokens": _STATS["total_tokens"]}


def review_stats() -> dict:
    return {"runs": _STATS["runs"], "degraded_runs": _STATS["degraded_runs"],
            "empty_evidence": _STATS["empty_evidence"],
            "failed_dimensions": dict(_STATS["failed_dimensions"]),
            "total_tokens": _STATS["total_tokens"]}


class ReviewState(TypedDict, total=False):
    contract_text: str
    contract_type: str
    complexity: str
    review_dimensions: List[str]
    completeness_result: Optional[dict]
    compliance_result: Optional[dict]
    risk_result: Optional[dict]
    final_report: Optional[dict]


def _get_llm(temperature: float = 0.3) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.get_active_model(),
        openai_api_key=settings.get_active_api_key(),
        openai_api_base=settings.get_active_base_url(),
        temperature=temperature,
    )


PLANNER_PROMPT = """你是一位合同审查规划专家。请分析以下合同，判断其类型和复杂度，并决定需要进行哪些维度的专项审查。

合同文本：
{contract_text}

请输出JSON格式：
{{
    "contract_type": "合同类型（如：租赁合同、劳动合同、买卖合同等）",
    "complexity": "simple/moderate/complex",
    "review_dimensions": ["completeness", "compliance", "risk"]
}}

复杂度判断标准：
- simple: 简短合同（<1000字），条款少于5条 → 只需 completeness + risk
- moderate: 中等合同（1000-3000字），有标准条款 → completeness + compliance + risk
- complex: 复杂合同（>3000字），涉及多方/多领域 → completeness + compliance + risk（全部维度）

只输出JSON，不要其他内容。"""


COMPLETENESS_PROMPT = """你是一位合同条款完整性审查专家。请检查以下合同是否缺失必要条款。

合同类型：{contract_type}
合同文本：
{contract_text}

{law_context}

请检查以下必要条款是否存在：
1. 当事人信息条款
2. 标的条款
3. 价款/报酬条款
4. 履行期限和方式条款
5. 违约责任条款
6. 争议解决条款
7. 保密条款（如适用）
8. 不可抗力条款
9. 合同解除条款
10. 知识产权条款（如适用）

请输出JSON格式：
{{
    "dimension": "completeness",
    "missing_clauses": [
        {{
            "clause_name": "缺失条款名称",
            "importance": "high/medium/low",
            "suggestion": "建议补充的内容"
        }}
    ],
    "existing_clauses": ["已存在的条款名称"],
    "completeness_score": 75
}}"""


COMPLIANCE_PROMPT = """你是一位法律合规审查专家。请检查以下合同条款是否符合相关法律法规。

合同类型：{contract_type}
合同文本：
{contract_text}

{law_context}

请逐条检查合同条款的法律合规性，引用具体法律条文。

请输出JSON格式：
{{
    "dimension": "compliance",
    "compliance_issues": [
        {{
            "clause": "相关条款原文",
            "law_reference": "违反的法律条文",
            "issue": "合规问题描述",
            "severity": "high/medium/low",
            "suggestion": "修改建议"
        }}
    ],
    "compliance_score": 80
}}"""


RISK_PROMPT = """你是一位合同风险识别专家。请识别以下合同中对各方不利的风险条款。

合同类型：{contract_type}
合同文本：
{contract_text}

{law_context}

请识别以下类型的风险：
1. 霸王条款（权利义务严重不对等）
2. 模糊表述（可能导致歧义）
3. 漏洞条款（可能被恶意利用）
4. 不合理限制条款

请输出JSON格式：
{{
    "dimension": "risk",
    "risk_items": [
        {{
            "level": "high/medium/low",
            "clause": "原条款文本",
            "risk_type": "霸王条款/模糊表述/漏洞条款/不合理限制",
            "reason": "风险原因",
            "suggestion": "修改建议"
        }}
    ],
    "risk_score": 65
}}"""


REVIEWER_PROMPT = """你是一位资深合同审查汇总专家。请汇总以下多个维度的专项审查结果，生成最终的合同审查报告。

合同类型：{contract_type}
合同复杂度：{complexity}

完整性审查结果：
{completeness_result}

合规审查结果：
{compliance_result}

风险识别结果：
{risk_result}

请汇总以上结果，去重、按风险等级排序，生成最终报告。

请输出JSON格式：
{{
    "risk_items": [
        {{
            "level": "high/medium/low",
            "clause": "原条款文本",
            "reason": "风险原因",
            "suggestion": "修改建议",
            "dimension": "completeness/compliance/risk"
        }}
    ],
    "missing_clauses": ["缺失的条款名称"],
    "summary": "审查总结",
    "score": 72,
    "dimension_scores": {{
        "completeness": 75,
        "compliance": 80,
        "risk": 65
    }}
}}"""


async def plan_review(contract_text: str, rec=None) -> dict:
    llm = _get_llm(temperature=0.1)
    prompt = ChatPromptTemplate.from_template(PLANNER_PROMPT)
    chain = prompt | llm | StrOutputParser()

    try:
        result = await ainvoke_with_usage(chain, {"contract_text": contract_text[:5000]}, rec)
        plan = parse_json_result(result)
        plan.setdefault("review_dimensions", ["completeness", "compliance", "risk"])
        plan["plan_degraded"] = False
        plan["plan_reason"] = ""
        return plan
    except Exception as e:  # noqa: BLE001
        text_len = len(contract_text)
        if text_len < 1000:
            dims, complexity = ["completeness", "risk"], "simple"
        elif text_len < 3000:
            dims, complexity = ["completeness", "compliance", "risk"], "moderate"
        else:
            dims, complexity = ["completeness", "compliance", "risk"], "complex"
        return {
            "contract_type": "通用合同",
            "complexity": complexity,
            "review_dimensions": dims,
            "plan_degraded": True,
            "plan_reason": f"Planner失败：{type(e).__name__}，使用默认维度",
        }


async def execute_completeness_review(contract_text: str, contract_type: str, law_context: str, rec=None) -> dict:
    llm = _get_llm(temperature=0.2)
    prompt = ChatPromptTemplate.from_template(COMPLETENESS_PROMPT)
    chain = prompt | llm | StrOutputParser()

    try:
        result = await ainvoke_with_usage(chain, {
            "contract_text": contract_text[:8000],
            "contract_type": contract_type,
            "law_context": law_context,
        }, rec)
        data = parse_json_result(result)
        data["degraded"] = False
        data["degraded_reason"] = ""
        return data
    except Exception as e:  # noqa: BLE001
        return {"dimension": "completeness", "missing_clauses": [], "existing_clauses": [],
                "completeness_score": None, "degraded": True,
                "degraded_reason": f"{type(e).__name__}: {str(e)[:60]}"}


async def execute_compliance_review(contract_text: str, contract_type: str, law_context: str, rec=None) -> dict:
    llm = _get_llm(temperature=0.2)
    prompt = ChatPromptTemplate.from_template(COMPLIANCE_PROMPT)
    chain = prompt | llm | StrOutputParser()

    try:
        result = await ainvoke_with_usage(chain, {
            "contract_text": contract_text[:8000],
            "contract_type": contract_type,
            "law_context": law_context,
        }, rec)
        data = parse_json_result(result)
        data["degraded"] = False
        data["degraded_reason"] = ""
        return data
    except Exception as e:  # noqa: BLE001
        return {"dimension": "compliance", "compliance_issues": [],
                "compliance_score": None, "degraded": True,
                "degraded_reason": f"{type(e).__name__}: {str(e)[:60]}"}


async def execute_risk_review(contract_text: str, contract_type: str, law_context: str, rec=None) -> dict:
    llm = _get_llm(temperature=0.2)
    prompt = ChatPromptTemplate.from_template(RISK_PROMPT)
    chain = prompt | llm | StrOutputParser()

    try:
        result = await ainvoke_with_usage(chain, {
            "contract_text": contract_text[:8000],
            "contract_type": contract_type,
            "law_context": law_context,
        }, rec)
        data = parse_json_result(result)
        data["degraded"] = False
        data["degraded_reason"] = ""
        return data
    except Exception as e:  # noqa: BLE001
        return {"dimension": "risk", "risk_items": [], "risk_score": None,
                "degraded": True, "degraded_reason": f"{type(e).__name__}: {str(e)[:60]}"}


async def aggregate_review(
    contract_type: str,
    complexity: str,
    completeness_result: dict,
    compliance_result: dict,
    risk_result: dict,
    failed_dimensions: List[str] = None,
    rec=None,
) -> dict:
    failed_dimensions = failed_dimensions or []
    llm = _get_llm(temperature=0.3)
    prompt = ChatPromptTemplate.from_template(REVIEWER_PROMPT)
    chain = prompt | llm | StrOutputParser()

    try:
        result = await ainvoke_with_usage(chain, {
            "contract_type": contract_type,
            "complexity": complexity,
            "completeness_result": json.dumps(completeness_result, ensure_ascii=False),
            "compliance_result": json.dumps(compliance_result, ensure_ascii=False),
            "risk_result": json.dumps(risk_result, ensure_ascii=False),
        }, rec)
        data = parse_json_result(result)
        data["aggregation"] = "llm"
        data["degraded"] = False
        data["degraded_reason"] = ""
        return data
    except Exception as e:  # noqa: BLE001
        all_risks = []
        for result in [completeness_result, compliance_result, risk_result]:
            if isinstance(result, dict):
                items = result.get("risk_items", result.get("compliance_issues",
                                                            result.get("missing_clauses", [])))
                all_risks.extend(items if isinstance(items, list) else [])

        missing = completeness_result.get("missing_clauses", []) if isinstance(completeness_result, dict) else []
        if isinstance(missing, list) and missing and isinstance(missing[0], dict):
            missing = [m.get("clause_name", str(m)) for m in missing]

        dims = {}
        for dim, r in (("completeness", completeness_result),
                       ("compliance", compliance_result), ("risk", risk_result)):
            if dim in failed_dimensions or not isinstance(r, dict) or r.get("degraded"):
                dims[dim] = None
            else:
                dims[dim] = r.get(_SCORE_KEYS[dim])

        return {
            "risk_items": all_risks,
            "missing_clauses": missing,
            "summary": "多维度审查完成（规则汇总）",
            "score": _weighted_score(dims),
            "dimension_scores": dims,
            "aggregation": "rule",
            "degraded": True,
            "degraded_reason": f"Reviewer失败：{type(e).__name__}，使用规则汇总",
        }


@tool_access.with_agent("contract_review_agent")
async def collaborative_review(contract_text: str) -> dict:
    trace_id = f"collab_review_{id(contract_text)}"
    trace_manager.start_trace(trace_id, "collaborative_review")
    trace_manager.add_step(trace_id, "observe", f"多Agent协作审查，合同长度{len(contract_text)}")

    records = []   # 收集每个 span，用于 token/耗时归因

    with span(trace_id, "planner", kind="llm") as sp:
        records.append(sp)
        plan = await plan_review(contract_text, rec=sp)

    contract_type = plan.get("contract_type", "通用合同")
    complexity = plan.get("complexity", "moderate")
    dimensions = plan.get("review_dimensions", ["completeness", "compliance", "risk"])
    trace_manager.add_step(trace_id, "think",
                           f"规划: 类型={contract_type}, 复杂度={complexity}, 维度={dimensions}")

    with span(trace_id, "retrieval", kind="tool") as sp:
        records.append(sp)
        law_context, evidence = await search_relevant_legal_info(
            contract_text, context_label="审查", return_meta=True)
    trace_manager.add_step(trace_id, "retrieval",
                           {"chars": evidence.get("chars"), "sources": evidence.get("sources")})

    executors = {
        "completeness": execute_completeness_review,
        "compliance": execute_compliance_review,
        "risk": execute_risk_review,
    }

    async def run_one(dim: str, fn):
        with span(trace_id, f"executor:{dim}", kind="agent") as sp:
            records.append(sp)
            return await fn(contract_text, contract_type, law_context, rec=sp)

    tasks = [(d, run_one(d, executors[d])) for d in dimensions if d in executors]
    attempted = [d for d, _ in tasks]
    skipped = [d for d in ("completeness", "compliance", "risk") if d not in attempted]

    import asyncio

    results = await asyncio.gather(*[t[1] for t in tasks], return_exceptions=True)

    res_map: Dict[str, dict] = {}
    failed: List[str] = []
    reasons: Dict[str, str] = {}
    for (dim, _), r in zip(tasks, results):
        if isinstance(r, Exception):
            failed.append(dim)
            reasons[dim] = f"{type(r).__name__}: {str(r)[:60]}"
            res_map[dim] = {}
        elif isinstance(r, dict) and r.get("degraded"):
            failed.append(dim)
            reasons[dim] = r.get("degraded_reason") or "维度执行失败"
            res_map[dim] = r
        else:
            res_map[dim] = r if isinstance(r, dict) else {}

    trace_manager.add_step(trace_id, "act",
                           f"专项审查完成 {len(tasks)} 个维度，失败 {len(failed)} 个")
    if failed:
        trace_manager.add_step(trace_id, "degrade",
                               {"failed_dimensions": failed, "reasons": reasons})

    with span(trace_id, "reviewer", kind="llm") as sp:
        records.append(sp)
        final = await aggregate_review(
            contract_type, complexity,
            res_map.get("completeness", {}), res_map.get("compliance", {}),
            res_map.get("risk", {}),
            failed_dimensions=failed, rec=sp)

    # 维度分以各 Executor 的真实返回为准；失败维度为 None
    dim_scores: Dict[str, Optional[float]] = {}
    for dim in ("completeness", "compliance", "risk"):
        r = res_map.get(dim)
        if dim in failed or not isinstance(r, dict) or r.get("degraded"):
            dim_scores[dim] = None
        else:
            v = r.get(_SCORE_KEYS[dim])
            dim_scores[dim] = v if isinstance(v, (int, float)) else None

    plan_degraded = bool(plan.get("plan_degraded"))
    reviewer_degraded = bool(final.get("degraded"))
    evidence_degraded = bool(evidence.get("degraded"))
    degraded = bool(failed) or plan_degraded or reviewer_degraded or evidence_degraded

    score = final.get("score")
    if degraded or not isinstance(score, (int, float)):
        score = _weighted_score(dim_scores)

    all_reasons = dict(reasons)
    if plan_degraded:
        all_reasons["planner"] = plan.get("plan_reason", "Planner 降级")
    if reviewer_degraded:
        all_reasons["reviewer"] = final.get("degraded_reason", "Reviewer 降级")

    notices: List[str] = []
    if skipped:
        notices.append("本次规划未审查：" + "、".join(_DIM_LABELS.get(d, d) for d in skipped)
                       + "（按合同复杂度自动裁剪）。")
    if failed:
        detail = "；".join(
            f"{_DIM_LABELS.get(d, d)}（{reasons.get(d, '失败')}）" for d in failed)
        notices.append(f"以下维度未完成：{detail}，本次结论不含该维度。")
    if plan_degraded:
        notices.append("规划阶段降级，已使用默认审查维度。")
    if evidence_degraded:
        notices.append("未检索到可用的法规/案例依据，结论仅供参考。")
    if reviewer_degraded:
        notices.append("汇总阶段降级，已使用规则汇总。")

    usage = summarize(records)
    metrics = _bump_stats(failed, evidence, degraded, usage.get("total_tokens", 0))
    if degraded:
        trace_manager.add_step(trace_id, "degrade",
                               {"failed": failed, "plan": plan_degraded,
                                "reviewer": reviewer_degraded,
                                "evidence": evidence_degraded})

    trace_manager.add_step(trace_id, "usage", {
        "total_tokens": usage.get("total_tokens", 0),
        "agents": {k: {"tokens": v["tokens"], "ms": v["ms"]}
                   for k, v in (usage.get("agents") or {}).items()},
    })

    report = dict(final)
    report.update({
        "dimension_scores": dim_scores,
        "score": score,
        "failed_dimensions": failed,
        "skipped_dimensions": skipped,
        "degraded": degraded,
        "degraded_reasons": all_reasons,
        "evidence": evidence,
        "aggregation": final.get("aggregation", "llm"),
        "user_notice": " ".join(notices),
        "usage": usage,
        "metrics": metrics,
    })

    trace_manager.add_step(trace_id, "output", "协作审查报告生成完成")
    trace_manager.end_trace(trace_id)
    return report
