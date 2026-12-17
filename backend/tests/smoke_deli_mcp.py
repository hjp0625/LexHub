import asyncio
import sys

sys.path.insert(0, r"D:\LexAI\-LexAI\backend")
import tools  # noqa: E402
from harness import tool_service  # noqa: E402


async def main():
    case = await tool_service.invoke("search_case", {"keyword": "公司拖欠工资 法院怎么判"},
                                     agent_id="legal_agent", purpose="agent")
    print("CASE:", case.status, len(case.items), (case.error or {}).get("code"))
    for it in case.items[:2]:
        print("  -", it["law"][:40], "|", it["article_no"], "|", it["text"][:60].replace("\n", " "))

    law = await tool_service.invoke("search_law", {"keyword": "网络数据安全管理条例"},
                                    agent_id="legal_agent", purpose="agent")
    print("\nLAW:", law.status, len(law.items), law.source)
    for it in law.items[:3]:
        print("  -", it["law"][:40], "| source", it.get("source"), "|", it["text"][:50].replace("\n", " "))

    detail_id = next((i.get("law_id") for i in law.items if i.get("law_id")), "")
    if detail_id:
        d = await tool_service.invoke("get_law_detail", {"law_id": detail_id},
                                      agent_id="legal_agent", purpose="agent")
        print("\nDETAIL:", d.status, len(d.items), d.items[0]["text"][:60].replace("\n", " ") if d.items else "")


asyncio.run(main())
