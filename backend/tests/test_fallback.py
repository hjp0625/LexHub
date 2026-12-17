"""工具调用错误判定：类型优先，不再把 authentication 当协议错误。

    python tests/test_fallback.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harness.fallback import is_tool_call_error  # noqa: E402
from harness.tool_errors import AuthError, UpstreamError  # noqa: E402

OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + (f"  {detail}" if detail else ""))


def main():
    print("\n[1] 类型判断")
    check("ToolError 子类 → True", is_tool_call_error(UpstreamError("502")) is True)
    check("AuthError → True（工具错误类型）", is_tool_call_error(AuthError("bad key")) is True)

    print("\n[2] 协议关键词")
    check("tool_call 文本 → True", is_tool_call_error(ValueError("tool_call not supported")) is True)
    check("function_call 文本 → True",
          is_tool_call_error(ValueError("function_call is invalid")) is True)

    print("\n[3] 不该被当成协议错误")
    check("authentication → False（应显式暴露）",
          is_tool_call_error(ValueError("authentication failed")) is False)
    check("普通异常 → False", is_tool_call_error(RuntimeError("boom")) is False)
    check("超时错误 → False", is_tool_call_error(TimeoutError("timeout")) is False)

    print(f"\n结果：通过 {len(OK)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
