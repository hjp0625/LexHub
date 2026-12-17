import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("MEMORY_EMBED", "0")

from agents.legal_agent import stream_legal_chat  # noqa: E402
from harness.trace import trace_manager  # noqa: E402


async def main():
    sid = "smoke_citation_001"
    events = []
    text = ""
    async for ev in stream_legal_chat(
        message="公司把我辞退了，只给一个月工资，这样合法吗",
        session_id=sid, history=[], skill_id="legal_consultation",
    ):
        events.append(ev.get("type"))
        if ev.get("type") == "token":
            text += ev.get("content", "")

    print("事件类型:", sorted(set(events)))
    cites = [e for e in events if e == "citations"]
    print("citations 事件数:", len(cites))

    tr = trace_manager.get_trace(f"legal_agent_{sid}")
    if tr:
        steps = [(s.step_type, s.content[:30]) for s in tr.steps]
        print("trace 步骤:", steps[:6])
        print("有预检索:", any(s.content for s in tr.steps if s.step_type == "tool_call"))

    print("答案尾部:", text[-260:] if text else "（空）")


asyncio.run(main())
