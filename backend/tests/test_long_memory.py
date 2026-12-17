"""Run with python tests/test_long_memory.py from backend.

By default report all context deviations. Use --strict to fail on any deviation.
--json PATH saves the checkpoint results for comparing before and after changes.
The replay uses fixed replies, lexical recall and a temporary SQLite database.
"""

import argparse
import asyncio
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memory import long_term, manager, memory_agent, schema, store  # noqa: E402


DATASET = Path(__file__).with_name("long_memory_eval.jsonl")


def filler_turn(kind, number):
    if kind == "contract":
        return (
            f"第{number}轮，继续核对合同副本的签字页和附件是否齐全。",
            "可以逐页核对合同和附件，并将有疑问的条款单独列出来。",
        )
    if kind == "neutral":
        return "我们接着聊刚才提到的一般流程。", "好的。"
    if kind == "summary":
        return f"第{number}轮继续核对合同签字和附件是否齐全。", "好的。"
    raise ValueError(f"unknown filler: {kind}")


def inspect_checkpoint(case, checkpoint, agent):
    reader = agent
    if checkpoint.get("other_user"):
        reader = memory_agent.MemoryAgent(user_id=f"{case['id']}_other", session_id=f"{case['id']}_other")
    elif checkpoint.get("new_session"):
        reader = memory_agent.MemoryAgent(user_id=agent.user_id, session_id=f"{case['id']}_new")

    context = reader.build(checkpoint["query"])
    recent = "\n".join(message["content"] for message in context["chat_history"])
    tagged_recent = "\n".join(
        f"{'用户' if msg['role'] == 'user' else '模型'}:{msg['content']}"
        for msg in context["chat_history"]
    )
    profile = "\n".join(f"{key}：{value}" for key, value in reader.profile().items())
    original = "\n".join(
        message["content"]
        for message in store.get_messages(agent.session_id, limit=2 * checkpoint["after_turn"])
    )
    views = {
        "context": f"{context['summary']}\n{recent}\n{context['system_suffix']}",
        "history": f"{context['summary']}\n{tagged_recent}",
        "summary": context["summary"],
        "profile": profile,
        "original": original,
    }
    checks = []
    for field, should_exist in (("contains", True), ("excludes", False)):
        for view, values in checkpoint.get(field, {}).items():
            for value in values:
                present = value in views[view]
                checks.append({
                    "view": view,
                    "text": value,
                    "expected_present": should_exist,
                    "present": present,
                    "passed": present == should_exist,
                })
    return {
        "case": case["id"],
        "description": case["description"],
        "after_turn": checkpoint["after_turn"],
        "query": checkpoint["query"],
        "passed": all(check["passed"] for check in checks),
        "checks": checks,
        "observed": views,
    }


async def replay(cases):
    results = []
    for case in cases:
        agent = memory_agent.MemoryAgent(user_id=case["id"], session_id=case["id"])
        checkpoints = defaultdict(list)
        for checkpoint in case["checkpoints"]:
            checkpoints[checkpoint["after_turn"]].append(checkpoint)

        turns = case["turns"]
        for number in range(1, max(checkpoints) + 1):
            if number <= len(turns):
                turn = turns[number - 1]
                user, assistant = turn["user"], turn["assistant"]
            else:
                user, assistant = filler_turn(case["filler"], number)
            await agent.after_turn(user, assistant)
            for checkpoint in checkpoints.get(number, ()):
                results.append(inspect_checkpoint(case, checkpoint, agent))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="write the full checkpoint report")
    parser.add_argument("--strict", action="store_true", help="exit 1 if any checkpoint fails")
    args = parser.parse_args()
    cases = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]

    with tempfile.TemporaryDirectory(prefix="lexhub-memory-eval-") as directory:
        database = str(Path(directory) / "memory.db")
        with (
            patch.object(store, "DB_PATH", database),
            patch.object(schema, "DB_PATH", database),
            patch.object(store, "_conn", None),
            patch.object(schema, "_conn", None),
            patch.object(manager, "EMBED_ENABLED", False),
            patch.object(long_term, "EMBED_ENABLED", False),
        ):
            try:
                results = asyncio.run(replay(cases))
            finally:
                store.close()
                schema.close()

    passed = sum(result["passed"] for result in results)
    checks = [check for result in results for check in result["checks"]]
    print(f"Cases: {len(cases)} | Checkpoints: {passed}/{len(results)} | "
          f"Checks: {sum(check['passed'] for check in checks)}/{len(checks)}")
    for result in results:
        print(f"{'PASS' if result['passed'] else 'FAIL'} {result['case']} @ {result['after_turn']}")
        for check in result["checks"]:
            if not check["passed"]:
                issue = "missing" if check["expected_present"] else "unexpected"
                print(f"  {check['view']}: {issue} {check['text']}")

    if args.json:
        args.json.write_text(json.dumps({
            "recall": "lexical",
            "checkpoints": results,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return int(args.strict and passed != len(results))


if __name__ == "__main__":
    raise SystemExit(main())
