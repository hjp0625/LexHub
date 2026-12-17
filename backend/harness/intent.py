"""意图识别：判断"这句话要不要先查法条"。

为什么需要：
  用户不会说"请检索《劳动合同法》第八十七条"，而是说
  "公司把我辞退了，只给一个月工资，这样合法吗"——
  模型容易直接凭记忆回答，不调工具（评测里 t01 就是这样漏的）。

策略：**规则优先**（快、可测、零成本），LLM 只作为可选增强：
  - 寒暄/致谢/能力询问/常识/算术 → 不检索
  - 起草类（缺要素）→ 不检索，应先追问
  - 命中法律术语或典型纠纷场景 → 检索
  - 其余 → 交给模型自己判断（needs_retrieval=False + kind=neutral）
"""
import asyncio
import json
import os
import re
from typing import Any, Dict, List, Optional

# 明确不需要检索的类型
CHITCHAT_PATTERNS = [
    r"^(你好|您好|hi|hello|在吗|有人吗)[!！。.~～]*$",
    r"(谢谢|感谢|辛苦了|多谢)",
    r"(你是谁|你叫什么|你能做什么|你会什么|怎么用|使用说明)",
    r"(天气|气温|下雨|股票|汇率)",
    r"^[\d\s\+\-\*/=？?]+$",
    r"(等于几|1\+1|算一下)",
]

CLARIFY_HINTS = ("起草", "拟一份", "写一份", "写份", "帮我写", "给我模板", "生成一份", "出一份")

# 法律术语（强信号）
LEGAL_TERMS = (
    "法律", "法条", "法规", "条文", "第.*条", "民法典", "刑法", "劳动合同法", "劳动法",
    "合同法", "公司法", "婚姻法", "继承法", "侵权", "违约", "赔偿", "补偿", "责任",
    "权利", "义务", "合法", "违法", "犯罪", "起诉", "诉讼", "仲裁", "判决", "法院",
    "合同", "协议", "条款", "押金", "定金", "工资", "加班", "社保", "工伤", "辞退",
    "开除", "解雇", "离职", "竞业", "保密", "租赁", "房东", "租客", "借款", "利息",
    "离婚", "抚养", "彩礼", "继承", "遗嘱", "交通事故", "保险", "医疗", "著作权",
    "商标", "专利", "股权", "破产", "执行", "拘留", "取保", "缓刑",
)

# 典型纠纷场景（弱信号，但组合起来很强）
SCENARIO_PATTERNS = (
    r"被(辞|开除|解雇|撞|骗|拖欠|欠|扣|罚|打|伤)",
    r"(不给|不发|不退|不还|不赔|不承认|拖着|赖着)",
    r"(怎么办|怎么维权|能不能|可以吗|合法吗|该不该|要不要|赔多少|判几年|怎么算)",
    r"(老板|公司|房东|租客|对方|邻居|医院|学校).{0,8}(不给|不退|不赔|拖欠|违法|责任)",
)

LEGAL_RE = re.compile("|".join(LEGAL_TERMS))
SCENARIO_RE = re.compile("|".join(SCENARIO_PATTERNS))
CHITCHAT_RE = [re.compile(p) for p in CHITCHAT_PATTERNS]


def classify(message: str) -> Dict[str, Any]:
    """返回 {needs_retrieval, kind, confidence, reason}。

    kind: chitchat | clarify | legal | neutral
    """
    text = (message or "").strip()
    if not text:
        return {"needs_retrieval": False, "kind": "chitchat", "confidence": 1.0, "reason": "空消息"}

    # 1) 寒暄/常识
    if any(p.search(text) for p in CHITCHAT_RE) and not LEGAL_RE.search(text):
        return {"needs_retrieval": False, "kind": "chitchat", "confidence": 0.95,
                "reason": "寒暄/常识/算术"}

    # 2) 起草类：应先追问要素，不要直接查法条
    if any(h in text for h in CLARIFY_HINTS) and not SCENARIO_RE.search(text):
        return {"needs_retrieval": False, "kind": "clarify", "confidence": 0.8,
                "reason": "起草类需求，应先追问要素"}

    # 3) 法律术语 / 纠纷场景
    if len(text) < 8 and not LEGAL_RE.search(text):
        return {"needs_retrieval": False, "kind": "neutral", "confidence": 0.4,
                "reason": "过短且无法律术语，倾向追问"}

    legal_hits: List[str] = LEGAL_RE.findall(text)
    scenario_hits = SCENARIO_RE.findall(text)
    if legal_hits or scenario_hits:
        conf = 0.9 if legal_hits else 0.75
        reason = f"命中法律术语 {len(legal_hits)} 个" if legal_hits else "命中纠纷场景"
        return {"needs_retrieval": True, "kind": "legal", "confidence": conf,
                "reason": reason, "signals": list(legal_hits)[:5]}

    # 4) 其余：不强制检索，交给模型
    return {"needs_retrieval": False, "kind": "neutral", "confidence": 0.5,
            "reason": "无明显信号"}



# ------------------------------------------------------------------ LLM 分类（可选增强）
LLM_INTENT = os.getenv("LLM_INTENT", "1") == "1"

_SYSTEM = """你是法律助手的意图分类器。判断用户这句话是否需要先检索法律条文/案例。
只输出一个 JSON 对象，不要解释，不要代码块：
{"needs_retrieval": true/false, "kind": "legal|chitchat|clarify|neutral",
 "tool": "search_law|search_case|none", "reason": "不超过20字"}

判定规则：
- 寒暄、致谢、问你能做什么、天气、算术 → chitchat, false
- 用户说"帮我写/起草/拟一份"但没给具体要素 → clarify, false
- 涉及权利义务、合同、赔偿、工资、工伤、辞退、押金、离婚、诉讼等 → legal, true
- 用户提供了一段文本并要求提取其中引用的法律 → legal, true, tool=lookup_law_references
- 用户明确问案例/判例/法院怎么判 → legal, true, tool=search_case
- 其余法律问题 → legal, true, tool=search_law
- 完全无法判断 → neutral, false
"""

_FEWSHOT = """示例：
用户：公司把我辞退了，只给一个月工资，这样合法吗
输出：{"needs_retrieval": true, "kind": "legal", "tool": "search_law", "reason": "辞退/工资纠纷"}

用户：谢谢
输出：{"needs_retrieval": false, "kind": "chitchat", "tool": "none", "reason": "致谢"}

用户：帮我起草一份合同
输出：{"needs_retrieval": false, "kind": "clarify", "tool": "none", "reason": "缺要素，先追问"}

用户：这份合同里引用了哪些法律：《民法典》和《劳动合同法》
输出：{"needs_retrieval": true, "kind": "legal", "tool": "lookup_law_references", "reason": "从文本提取引用"}

用户：法院一般怎么判拖欠工资的案子
输出：{"needs_retrieval": true, "kind": "legal", "tool": "search_case", "reason": "问判例"}
"""

VALID_KINDS = {"legal", "chitchat", "clarify", "neutral"}
VALID_TOOLS = {"search_law", "search_case", "lookup_law_references", "none"}


def _parse_json(text: str) -> Optional[Dict[str, Any]]:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


async def _llm_classify(message: str) -> Optional[Dict[str, Any]]:
    try:
        from config import settings

        if not settings.is_api_key_configured():
            return None
        from config import get_llm

        llm = get_llm(temperature=0)
        resp = await llm.ainvoke(_SYSTEM + "\n" + _FEWSHOT + f"\n用户：{message}\n输出：")
        data = _parse_json(getattr(resp, "content", "") or "")
        if not data:
            return None
        kind = data.get("kind") if data.get("kind") in VALID_KINDS else "neutral"
        tool = data.get("tool") if data.get("tool") in VALID_TOOLS else "none"
        return {
            "needs_retrieval": bool(data.get("needs_retrieval")) and kind == "legal",
            "kind": kind,
            "tool": tool,
            "confidence": 0.8,
            "reason": str(data.get("reason", ""))[:40],
            "source": "llm",
        }
    except Exception:
        return None


async def classify_async(message: str, use_llm: bool = None) -> Dict[str, Any]:
    """规则优先；规则不确定时才问 LLM（省成本、可降级）。"""
    rule = classify(message)
    rule["source"] = "rule"

    use_llm = LLM_INTENT if use_llm is None else use_llm
    # 规则已经很有把握的类型，不再花一次 LLM 调用
    if not use_llm or rule["kind"] in ("chitchat", "clarify") or rule["needs_retrieval"]:
        return rule

    llm_result = await _llm_classify(message)
    if llm_result:
        return llm_result
    return rule


# 用户已经明确说了要查什么（法条/案例/条号），模型大概率会自己调工具，不需要代查
EXPLICIT_HINTS = re.compile(r"(法条|条文|第[一二三四五六七八九十百零\d]+条|案例|判例|知识库|检索一下|查一下)")

CASE_HINTS = re.compile(r"(案例|判例|判决|怎么判|法院判|法院一般)")


def should_preretrieve(intent: Dict[str, Any], allowed_tools, message: str = "") -> bool:
    """是否代模型预检索：只针对"口语化、没明说要查"的法律问题。

    显式提到法条/案例/条号的，交给模型自己调（避免重复检索、破坏多工具任务）。
    """
    allowed = allowed_tools or set()
    if not intent.get("needs_retrieval"):
        return False
    if EXPLICIT_HINTS.search(message or ""):
        return False
    return bool(preretrieval_tool(intent, allowed, message))


def preretrieval_tool(intent: Dict[str, Any], allowed_tools, message: str) -> str:
    """选预检索用哪个工具：问"怎么判/案例"走 search_case，其余走 search_law。"""
    allowed = allowed_tools or set()
    if CASE_HINTS.search(message or "") and "search_case" in allowed:
        return "search_case"
    if "search_law" in allowed:
        return "search_law"
    return ""
