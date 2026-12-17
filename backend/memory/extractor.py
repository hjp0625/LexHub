"""候选记忆抽取（Mem0 的 extraction 阶段）。

无 LLM 版：规则抽 7 类要素，产出"可读的记忆句子" + metadata。
有 LLM 时只需替换 `extract`，manager 不动——这是 Mem0 的分层方式。
"""
import re
from typing import Dict, List

LABELS = {
    "身份": "用户身份",
    "所在地": "所在地",
    "涉及金额": "涉及金额",
    "关键时间": "关键时间",
    "合同类型": "合同类型",
    "诉求": "诉求",
    "输出偏好": "输出偏好",
}

MOVE_RE = re.compile(r"(?:搬到|搬去|搬到了|现在住在|现在在)([\u4e00-\u9fa5]{2,8})")
MONEY_RE = re.compile(r"(\d+(?:\.\d+)?\s*(?:万元|万|元))")
TIME_RE = re.compile(r"(\d{4}\s*年(?:\s*\d{1,2}\s*月)?|\d{1,2}\s*月\s*\d{1,2}\s*日|\d+\s*天前|上周|昨天|今天)")
LOC_RE = re.compile(r"我(?:在|住在|人在)([\u4e00-\u9fa5]{2,8})")
PLACE_WORK_RE = re.compile(r"(?:在|到)([\u4e00-\u9fa5]{2,8})(?:跑单|工作|上班|打工|生活|居住|做生意)")
ROLE_RE = re.compile(r"我是(?:一名|一个|个)?([\u4e00-\u9fa5]{2,10})")
PREF_RE = re.compile(r"(?:以后|今后|下次)[^，。；]{0,8}?(?:用|按照|按|要)([\u4e00-\u9fa5A-Za-z0-9]{2,20})")
CONTRACT_RE = re.compile(r"(租赁|买卖|劳动|借款|装修|服务|承揽|运输)合同")
DISPUTE_RULES = [
    (("拖欠", "欠薪", "不发工资", "克扣工资"), "拖欠工资"),
    (("工伤", "上班受伤", "受伤"), "工伤"),
    (("辞退", "开除", "违法解除"), "违法解除"),
    (("离婚", "抚养", "彩礼"), "婚姻家庭"),
    (("押金", "退租", "房东"), "押金纠纷"),
    (("车祸", "交通事故", "撞"), "交通事故"),
]
BAD_VALUE = ("哪", "什么", "这件", "那件", "怎么")
NEED_RE = re.compile(r"(?:我想|我要|我要求|希望)([\u4e00-\u9fa5，、]{2,30})")

# 删除意图
DELETE_RE = re.compile(r"(忘掉|忘记|删掉|删除|不用记|别记|不要再记)")
NEGATE_RE = re.compile(r"(不是|不再|已经不在|改成|换成|改为|变成)")


def _clean(v: str) -> str:
    """去掉捕获时带上的语气词/标点：'上海了' → '上海'。"""
    return re.sub(r"[了的呢啊吧呀嘛，。；！？\s]+$", "", v or "").strip()


def extract(text: str, kind: str = "fact") -> List[Dict]:
    """返回 [{"memory": "用户身份：外卖员", "metadata": {"key":"身份","kind":"fact"}}]"""
    if not text:
        return []
    pairs: Dict[str, str] = {}
    if m := ROLE_RE.search(text):
        role = _clean(m.group(1))
        if role and role not in ("想", "要", "在", "的", "不"):
            pairs["身份"] = role
    for _re in (LOC_RE, PLACE_WORK_RE, MOVE_RE):
        if m := _re.search(text):
            v = m.group(1)
            v = _clean(v)
            if v and not any(b in v for b in BAD_VALUE):
                pairs["所在地"] = v
            break
    if m := CONTRACT_RE.search(text):
        pairs["合同类型"] = m.group(1) + "合同"
    if m := MONEY_RE.search(text):
        pairs["涉及金额"] = m.group(1).replace(" ", "")
    if m := TIME_RE.search(text):
        pairs["关键时间"] = m.group(1)
    if m := PREF_RE.search(text):
        pairs["输出偏好"] = m.group(1)
    if m := NEED_RE.search(text):
        pairs["诉求"] = m.group(1)[:30]
    for keys, label in DISPUTE_RULES:
        if any(k in text for k in keys):
            pairs["争议类型"] = label
            break

    out = []
    for key, value in pairs.items():
        out.append({
            "memory": f"{LABELS.get(key, key)}：{value}",
            "metadata": {"key": key, "kind": kind, "source": "rule"},
        })
    return out


DELETE_KEY_HINTS = {
    "住": "所在地", "搬": "所在地", "身份": "身份", "职业": "身份",
    "金额": "涉及金额", "钱": "涉及金额", "偏好": "输出偏好", "格式": "输出偏好",
}


def delete_targets(text: str) -> List[str]:
    """从"忘掉XX"里推断要删哪类记忆（按 key）。"""
    return [k for word, k in DELETE_KEY_HINTS.items() if word in (text or "")]


def is_delete_intent(text: str) -> bool:
    return bool(text and DELETE_RE.search(text))


def is_negation(text: str) -> bool:
    return bool(text and NEGATE_RE.search(text))
