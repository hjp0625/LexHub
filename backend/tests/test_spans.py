"""Span 与 token 归因测试。

    python tests/test_spans.py
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harness import spans  # noqa: E402

OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + (f"  {detail}" if detail else ""))


class FakeResponse:
    def __init__(self, usage=None, text=""):
        self.llm_output = {"token_usage": usage} if usage else {}
        msg = type("Msg", (), {"usage_metadata": usage, "content": text})()
        gen = type("Gen", (), {"text": text, "message": msg})()
        self.generations = [[gen]]


def test_token_counter():
    print("\n[1] TokenCounter")
    c = spans.TokenCounter()
    c.on_llm_end(FakeResponse({"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}))
    c.on_llm_end(FakeResponse({"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}))
    check("累计 total", c.total_tokens == 180, str(c.total_tokens))
    check("累计 prompt", c.prompt_tokens == 150, str(c.prompt_tokens))

    c2 = spans.TokenCounter()
    c2.on_llm_end(FakeResponse(text="这是一段中文输出"))
    check("无 usage 时按字符估算", c2.total_tokens > 0, str(c2.total_tokens))


def test_span_record():
    print("\n[2] span 记录")
    captured = []
    orig = spans.trace_manager.add_step

    def fake_add(trace_id, step_type, content, metadata=None):
        captured.append((trace_id, step_type, content, metadata or {}))
    spans.trace_manager.add_step = fake_add
    try:
        with spans.span("t1", "executor:risk", kind="agent") as sp:
            sp.tokens = 42
        check("写出 span step", any(c[1] == "span" for c in captured), str(captured[-1][:2]))
        meta = captured[-1][3]
        check("含 tokens", meta.get("tokens") == 42, str(meta))
        check("含 duration", "duration_ms" in meta, str(meta.keys()))
        check("status=ok", meta.get("status") == "ok", str(meta.get("status")))

        captured.clear()
        try:
            with spans.span("t2", "planner") as sp:
                raise TimeoutError("boom")
        except TimeoutError:
            pass
        meta2 = captured[-1][3]
        check("异常 span 标记 error", meta2.get("status") == "error", str(meta2))
        check("记录错误信息", "TimeoutError" in meta2.get("error", ""), meta2.get("error", ""))
    finally:
        spans.trace_manager.add_step = orig


def test_summarize():
    print("\n[3] 汇总")
    a = spans.SpanRecord(name="planner", duration_ms=100, tokens=50)
    b = spans.SpanRecord(name="executor:risk", duration_ms=200, tokens=80, status="error")
    u = spans.summarize([a, b])
    check("total_tokens", u["total_tokens"] == 130, str(u["total_tokens"]))
    check("包含两个 agent", len(u["agents"]) == 2, str(list(u["agents"])))
    check("保留状态", u["agents"]["executor:risk"]["status"] == "error", str(u["agents"]))


def test_ainvoke_with_usage():
    print("\n[4] ainvoke_with_usage")

    class FakeChain:
        async def ainvoke(self, inputs, config=None):
            for cb in (config or {}).get("callbacks", []):
                cb.on_llm_end(FakeResponse({"prompt_tokens": 77, "total_tokens": 77}))
            return "ok"

    rec = spans.SpanRecord(name="x")
    out = asyncio.run(spans.ainvoke_with_usage(FakeChain(), {"a": 1}, rec))
    check("返回值透传", out == "ok")
    check("tokens 记到 span", rec.tokens == 77, str(rec.tokens))

    class NoUsageChain:
        async def ainvoke(self, inputs, config=None):
            for cb in (config or {}).get("callbacks", []):
                cb.on_llm_end(FakeResponse(text="输出"))
            return "ok"

    rec2 = spans.SpanRecord(name="y")
    asyncio.run(spans.ainvoke_with_usage(NoUsageChain(), {"prompt": "这是一段很长的中文提示" * 10}, rec2))
    check("无 usage 时估算 prompt", rec2.tokens >= 70, str(rec2.tokens))


def main():
    test_token_counter()
    test_span_record()
    test_summarize()
    test_ainvoke_with_usage()
    print(f"\n结果：通过 {len(OK)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
