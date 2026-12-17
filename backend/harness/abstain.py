"""拒答（abstention）：没有可靠依据时，明确说"资料不足"，而不是编。

两种时机：
  1. **回答前**：预检索结果为空 → 直接拒答（省掉一次模型调用，也避免编造）；
  2. **回答后**：引用核验比例太低 → 追加强提示，并标记 abstain。

判定输入：意图、引用列表（含 verified）、是否有过成功检索、最高相似度。
阈值都可用环境变量调整。
"""
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


MIN_VERIFIED_RATIO = _env_float("ABSTAIN_MIN_VERIFIED_RATIO", 0.5)
MIN_TOP_SCORE = _env_float("ABSTAIN_MIN_TOP_SCORE", 0.45)

REFUSAL_MESSAGE = (
    "抱歉，我没有在本地法条库中检索到与您问题直接相关的条文，"
    "无法给出有法条依据的结论。\n\n"
    "为避免误导，我先不作判断。您可以补充以下信息，我再帮您查：\n"
    "1. 涉及的法律名称或争议类型（如劳动合同、租赁、工伤、离婚）；\n"
    "2. 关键事实（时间、金额、合同约定、对方主体）；\n"
    "3. 您希望达到的结果（赔偿、解除、确认无效等）。"
)

LOW_SCORE_MESSAGE = (
    "\n\n> ⚠️ 提示：本次检索的最高相似度偏低，法条与问题的匹配度可能不足，结论仅供参考。"
)

WARN_MESSAGE = (
    "\n\n> ⚠️ 提示：以上引用的部分法条未能在本地法条库中核验，"
    "结论仅供参考，建议以官方文本为准。"
)


@dataclass
class Decision:
    level: str = "none"                 # none | warn | refuse
    reason: str = ""
    message: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)

    @property
    def abstain(self) -> bool:
        return self.level != "none"

    def to_dict(self) -> Dict[str, Any]:
        return {"level": self.level, "reason": self.reason,
                "message": self.message, "metrics": self.metrics}


def evaluate(citations: List[Dict[str, Any]], intent: Optional[Dict[str, Any]] = None,
             had_retrieval: bool = False,
             top_score: Optional[float] = None) -> Decision:
    """根据证据质量给出 none / warn / refuse。"""
    intent = intent or {}
    needs = bool(intent.get("needs_retrieval"))
    law_cites = [c for c in (citations or []) if c.get("kind", "law") == "law"]
    total = len(law_cites)
    verified = sum(1 for c in law_cites if c.get("verified") is True)
    ratio = (verified / total) if total else 0.0
    metrics = {"citations": total, "verified": verified, "verified_ratio": round(ratio, 3),
               "had_retrieval": had_retrieval, "top_score": top_score,
               "needs_retrieval": needs}

    if not needs:
        return Decision("none", "非检索类问题", metrics=metrics)

    if total == 0:
        # 回答已经生成，**不再追加整段拒答**（否则正文与结尾自相矛盾）；
        # 真正的拒答只在回答前（early_refuse）做。
        if not had_retrieval:
            return Decision("warn", "未检索到法条，回答无引用",
                            "\n\n> ⚠️ 本回答未引用具体法条，仅供参考。", metrics)
        return Decision("warn", "检索结果无法核验为法条",
                        "\n\n> ⚠️ 本次未检索到可核验的法条依据，结论仅供参考，"
                        "建议以官方文本为准。", metrics)

    if ratio < MIN_VERIFIED_RATIO:
        return Decision("warn", f"核验通过率过低（{ratio:.0%}）", WARN_MESSAGE, metrics)

    if top_score is not None and top_score < MIN_TOP_SCORE:
        return Decision("warn", f"最高相似度偏低（{top_score:.2f}）", LOW_SCORE_MESSAGE, metrics)

    return Decision("none", "证据充分", metrics=metrics)


def early_refuse(intent: Optional[Dict[str, Any]], outcome: Any) -> Optional[Decision]:
    """回答前的拒答：预检索明确为空时直接拒绝，不进入模型。"""
    if not (intent or {}).get("needs_retrieval"):
        return None
    if outcome is None:
        return None
    status = getattr(outcome, "status", "")
    items = getattr(outcome, "items", []) or []
    if status == "empty" or (status == "ok" and not items):
        return Decision("refuse", "预检索为空", REFUSAL_MESSAGE,
                        {"citations": 0, "verified": 0, "had_retrieval": True})
    return None
