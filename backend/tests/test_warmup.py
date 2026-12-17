"""启动预热测试（mock 模型与外部调用，不联网）。

    python tests/test_warmup.py
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tools  # noqa: F401,E402
from harness import warmup  # noqa: E402
from knowledge import corpus  # noqa: E402
from tools import deli_mcp, deli_tools  # noqa: E402

OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + (f"  {detail}" if detail else ""))


def set_env(**kw):
    old = {k: os.environ.get(k) for k in kw}
    for k, v in kw.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = str(v)
    return old


def restore_env(old):
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def test_ready():
    print("\n[1] 正常预热")
    orig = (corpus.encode, corpus.query, deli_mcp.available, deli_mcp._ensure_session)
    corpus.encode = lambda texts, **kw: [[0.1, 0.2] for _ in texts]
    corpus.query = lambda q, top_k=None, where=None: []
    deli_mcp.available = lambda: True

    async def fake_session(*a, **kw):
        return None

    deli_mcp._ensure_session = fake_session
    old = set_env(WARMUP_ENABLED="1", WARMUP_LOCAL="1", WARMUP_MCP="1",
                  WARMUP_DELI="0", WARMUP_QUERIES="劳动合同法,民法典")
    try:
        st = asyncio.run(warmup.run(force=True))
        check("status=ready", st["status"] == "ready", st["status"])
        check("local 完成", st["local"] is True)
        check("mcp 完成", st["mcp"] is True)
        check("默认不预取", st["prefetched"] == 0, str(st["prefetched"]))
        check("记录耗时", st["duration_ms"] >= 0, str(st["duration_ms"]))
    finally:
        restore_env(old)
        corpus.encode, corpus.query, deli_mcp.available, deli_mcp._ensure_session = orig


def test_degraded():
    print("\n[2] 本地失败 → degraded，但不影响 MCP")
    orig = (corpus.encode, deli_mcp.available, deli_mcp._ensure_session)
    def boom(texts, **kw):
        raise RuntimeError("模型加载失败")
    corpus.encode = boom
    deli_mcp.available = lambda: True

    async def fake_session(*a, **kw):
        return None

    deli_mcp._ensure_session = fake_session
    old = set_env(WARMUP_ENABLED="1", WARMUP_LOCAL="1", WARMUP_MCP="1", WARMUP_DELI="0")
    try:
        st = asyncio.run(warmup.run(force=True))
        check("status=degraded", st["status"] == "degraded", st["status"])
        check("local=False", st["local"] is False)
        check("mcp 仍完成", st["mcp"] is True)
        check("记录错误", any("local" in e for e in st["errors"]), str(st["errors"]))
    finally:
        restore_env(old)
        corpus.encode, deli_mcp.available, deli_mcp._ensure_session = orig


def test_prefetch():
    print("\n[3] 外部预取（默认关闭，显式打开）")
    orig = (corpus.encode, corpus.query, deli_mcp.available, deli_mcp._ensure_session,
            deli_tools.deli_law_search_items)
    corpus.encode = lambda texts, **kw: [[0.1] for _ in texts]
    corpus.query = lambda q, top_k=None, where=None: []
    deli_mcp.available = lambda: True

    async def fake_session(*a, **kw):
        return None

    calls = {"n": 0}

    async def fake_search(q, top_k=3):
        calls["n"] += 1
        return [{"law": "X"}]

    deli_mcp._ensure_session = fake_session
    deli_tools.deli_law_search_items = fake_search
    old = set_env(WARMUP_ENABLED="1", WARMUP_DELI="1", WARMUP_DELI_LIMIT="2",
                  WARMUP_QUERIES="a,b,c,d")
    try:
        st = asyncio.run(warmup.run(force=True))
        check("预取 2 条", st["prefetched"] == 2, str(st["prefetched"]))
        check("按 limit 截断", calls["n"] == 2, str(calls["n"]))
    finally:
        restore_env(old)
        (corpus.encode, corpus.query, deli_mcp.available, deli_mcp._ensure_session,
         deli_tools.deli_law_search_items) = orig


def test_disabled():
    print("\n[4] 总开关关闭")
    old = set_env(WARMUP_ENABLED="0")
    try:
        st = asyncio.run(warmup.run(force=True))
        check("status=ready", st["status"] == "ready", st["status"])
        check("未做本地预热", st["local"] is False)
        check("未做 MCP 预热", st["mcp"] is False)
    finally:
        restore_env(old)


def main():
    test_ready()
    test_degraded()
    test_prefetch()
    test_disabled()
    print(f"\n结果：通过 {len(OK)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
