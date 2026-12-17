"""法规/案例检索的工具函数（供审查类流程使用）。

注意：这里统一走 `harness.tool_service`，不再直接 `tool.ainvoke`
（工具已返回结构化结果，直调会拿到 dict，导致静默降级为空）。
"""
import json
import os
import re
from typing import List, Optional

from tools.law_parser import parse_law_references


def extract_law_id(search_result: str) -> str:
    match = re.search(r"lawId:\s*(\S+)", search_result)
    return match.group(1).strip() if match else ""


def parse_json_result(raw: str) -> dict:
    cleaned = raw.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()
    start_idx = cleaned.find("{")
    end_idx = cleaned.rfind("}")
    if start_idx != -1 and end_idx != -1:
        cleaned = cleaned[start_idx:end_idx + 1]
    return json.loads(cleaned)


CASE_TRIGGER_RE = re.compile(r"案例|判例|判决|诉讼|仲裁|纠纷|争议|违约|赔偿|起诉|维权")


def _need_case(text: str, law_chars: int, mode: str = None) -> bool:
    """案例检索按需触发：默认 auto。

    auto：有法规上下文且问题不带争议/诉讼色彩 → 不查案例（省 20-30s 和积分）。
    """
    mode = (mode or os.getenv("LAW_CASE_MODE", "auto")).lower()
    if mode == "never":
        return False
    if mode == "always":
        return True
    if law_chars == 0:
        return True
    return bool(CASE_TRIGGER_RE.search(text or ""))


async def search_relevant_legal_info(
    text: str,
    default_law_keywords: Optional[List[str]] = None,
    default_case_keyword: str = "合同纠纷",
    context_label: str = "审查",
    agent_id: str = "contract_review_agent",
    return_meta: bool = False,
    case_mode: str = None,
):
    """为审查类流程准备法规/案例上下文。

    - **并行**：多个法规关键词、法规详情、案例检索并发执行；
    - **按需**：只有问题带争议/诉讼色彩（或法规为空）时才查案例；
    - 走统一工具服务，结果由 MCP 层做 SQLite 缓存。
    """
    import asyncio

    from harness import tool_service

    law_refs = parse_law_references(text)
    context_parts: List[str] = []
    sources = set()

    if default_law_keywords is None:
        default_law_keywords = ["合同法", "民法典合同编"]
    search_keywords = law_refs[:3] if law_refs else default_law_keywords

    async def one_law(keyword: str):
        out = await tool_service.invoke("search_law", {"keyword": keyword},
                                        agent_id=agent_id, purpose="workflow")
        return keyword, out

    results = await asyncio.gather(*[one_law(k) for k in search_keywords],
                                   return_exceptions=True)

    law_ids: List[str] = []
    for item in results:
        if isinstance(item, Exception):
            continue
        keyword, out = item
        if out.status != "ok" or not out.items:
            continue
        sources.add(out.source or "unknown")
        context_parts.append(
            f"【法规检索 - {keyword}】\n{out.to_text(max_items=3, item_chars=300)}")
        law_id = next((i.get("law_id") for i in out.items
                       if i.get("law_id") and i.get("source") == "external"), "")
        if law_id and len(law_ids) < 2:
            law_ids.append(law_id)

    law_chars = sum(len(p) for p in context_parts)
    case_kw = (law_refs[:1] or [default_case_keyword])[0]
    want_case = bool(case_kw) and _need_case(text, law_chars, case_mode)

    # 详情与案例并行
    tasks = []
    if law_ids:
        tasks.extend(tool_service.invoke("get_law_detail", {"law_id": lid},
                                         agent_id=agent_id, purpose="workflow")
                                   for lid in law_ids)
    case_index = None
    if want_case:
        case_index = len(tasks)
        tasks.append(tool_service.invoke("search_case", {"keyword": case_kw},
                                         agent_id=agent_id, purpose="workflow"))

    if tasks:
        extra = await asyncio.gather(*tasks, return_exceptions=True)
        for i, r in enumerate(extra):
            if isinstance(r, Exception):
                continue
            if case_index is not None and i == case_index:
                if r.status == "ok" and r.items:
                    sources.add("case")
                    context_parts.append(
                        f"【案例检索 - {case_kw}】\n{r.to_text(max_items=2, item_chars=400)}")
            elif r.status == "ok" and r.items:
                context_parts.append(
                    f"【法规详情】\n{r.to_text(max_items=1, item_chars=1200)}")

    text_out = ""
    if context_parts:
        text_out = (f"以下是检索到的相关法规和案例，请在{context_label}时参考：\n\n"
                    + "\n\n".join(context_parts))

    meta = {
        "chars": len(text_out),
        "sources": sorted(sources),
        "law_keywords": len(search_keywords),
        "case_searched": want_case,
        "degraded": len(text_out) == 0,
        "reason": "" if text_out else "未检索到法规/案例（本地与外部均无结果）",
    }
    return (text_out, meta) if return_meta else text_out
