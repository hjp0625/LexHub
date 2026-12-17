"""Trace 落盘测试：写穿、重启后可查、无假数据。

    python tests/test_trace_store.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harness import trace_store  # noqa: E402
from harness.trace import trace_manager  # noqa: E402

OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + (f"  {detail}" if detail else ""))


def main():
    trace_store.clear()
    tid = f"test_trace_{int(time.time())}"

    print("\n[1] 写穿")
    t = trace_manager.start_trace(tid, "legal_agent")
    trace_manager.add_step(tid, "observe", "公司拖欠工资三个月")
    trace_manager.add_step(tid, "memory", {"mode": "semantic", "est_tokens": 120})
    trace_manager.add_step(tid, "tool_call", "search_law", {"step": 2})
    trace_manager.add_step(tid, "tool_call", "search_case", {"step": 3})
    trace_manager.add_step(tid, "budget", {"steps": 2, "tokens": 300})
    trace_manager.add_step(tid, "output", "根据《劳动合同法》第八十七条……")
    time.sleep(0.01)
    trace_manager.end_trace(tid, total_tokens=321)

    row = trace_store.get(tid)
    check("落库成功", row is not None)
    check("状态为 done", row and row["status"] == "done", str(row and row["status"]))
    check("步骤数正确", row and len(row["steps"]) == 6, str(row and len(row["steps"])))
    check("工具调用计数", row and row["tool_calls"] == 2, str(row and row["tool_calls"]))
    check("token 记录", row and row["total_tokens"] == 321, str(row and row["total_tokens"]))
    check("时长 > 0", row and row["duration_ms"] > 0, str(row and row["duration_ms"]))

    print("\n[2] 模拟重启（清空内存后仍可查）")
    trace_manager._traces.clear()
    t2 = trace_manager.get_trace(tid)
    check("重启后可读", t2 is not None)
    check("步骤保留", t2 and len(t2.steps) == 6, str(t2 and len(t2.steps)))
    check("to_dict 可用", t2 and t2.to_dict()["trace_id"] == tid)
    check("工具名解析", any(s.content == "search_law" for s in (t2.steps if t2 else [])))

    print("\n[3] 列表与统计")
    recent = trace_manager.get_recent_traces(10)
    check("列表包含该 trace", any(x.session_id == tid for x in recent), str(len(recent)))
    s = trace_manager.stats()
    check("统计有数据", s["traces"] >= 1, str(s))
    check("平均时长可用", s["avg_duration_ms"] > 0, str(s["avg_duration_ms"]))

    print("\n[4] 假数据已移除")
    ids = [x.session_id for x in trace_manager.get_recent_traces(50)]
    check("无 demo_ 前缀", not any(str(i).startswith("demo_") for i in ids), str(ids[:3]))

    trace_store.clear()
    print(f"\n结果：通过 {len(OK)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
