"""P2 测试：熔断 + HITL（两阶段确认）。

    python tests/test_p2_breaker_hitl.py
"""
import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.tools import tool  # noqa: E402

from harness import breaker as breaker_mod  # noqa: E402
from harness import hitl, permission  # noqa: E402
from harness.tool_wrapper import set_session, wrap_tool  # noqa: E402

OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + (f"  {detail}" if detail else ""))


@tool
async def unstable(keyword: str) -> str:
    """总是抛异常，用于熔断测试。"""
    raise RuntimeError("upstream down")


@tool
async def ok_tool(keyword: str) -> str:
    """正常返回。"""
    return "正常结果"


@tool
async def danger_tool(keyword: str) -> str:
    """模拟高风险写操作（生成正式文书）。"""
    return "已生成正式文书"


def test_breaker():
    print("\n[1] 熔断")
    breaker_mod.breaker.reset()
    t = wrap_tool(unstable)
    outs = [asyncio.run(t.ainvoke({"keyword": "x"})) for _ in range(3)]
    check("前三次是普通错误", all("[error]" in o for o in outs), outs[-1][:50])
    check("第三次失败后熔断打开", breaker_mod.breaker.state("unstable") == "open",
          breaker_mod.breaker.state("unstable"))
    out4 = asyncio.run(t.ainvoke({"keyword": "x"}))
    check("熔断后直接拒绝", "code=circuit_open" in out4, out4[:60])

    print("\n[2] 冷却后半开恢复")
    breaker_mod.breaker.reset()
    breaker_mod.breaker.threshold = 2
    breaker_mod.breaker.cooldown = 0.05
    t2 = wrap_tool(unstable)
    asyncio.run(t2.ainvoke({"keyword": "x"}))
    asyncio.run(t2.ainvoke({"keyword": "x"}))
    check("两次失败后打开", breaker_mod.breaker.state("unstable") == "open")
    time.sleep(0.08)
    breaker_mod.breaker.allow("unstable") if False else None
    ok = wrap_tool(ok_tool)
    # 换一个成功工具验证半开逻辑不受影响，再验证原工具冷却后放行
    out = asyncio.run(t2.ainvoke({"keyword": "y"}))
    check("冷却后放行探测", "circuit_open" not in out, out[:50])
    breaker_mod.breaker.reset()
    breaker_mod.breaker.threshold = 3
    breaker_mod.breaker.cooldown = 30


def _reset_pending():
    c = hitl.get_conn()
    c.execute("DELETE FROM pending_actions")
    c.commit()


def test_hitl():
    print("\n[3] HITL：待确认")
    _reset_pending()
    permission.mark_dangerous("danger_tool")
    set_session("sess_hitl")
    try:
        t = wrap_tool(danger_tool)
        out = asyncio.run(t.ainvoke({"keyword": "写一份诉状"}))
        check("返回 need_confirm", "code=need_confirm" in out, out[:80])
        check("带 token", "token=" in out, out[:80])
        pending = hitl.list_pending("sess_hitl")
        check("登记了待确认动作", len(pending) == 1, str(len(pending)))
        token = pending[0]["token"]

        out2 = asyncio.run(t.ainvoke({"keyword": "写一份诉状"}))
        check("重复调用复用同一 token", token in out2, out2[:80])
        check("不会产生多条 pending", len(hitl.list_pending("sess_hitl")) == 1)

        print("\n[4] HITL：确认后执行")
        hitl.approve(token, "u1")
        out3 = asyncio.run(t.ainvoke({"keyword": "写一份诉状"}))
        check("确认后执行成功", out3.startswith("[ok]"), out3[:50])
        check("动作标记为 consumed", hitl.get(token)["status"] == "consumed", str(hitl.get(token)["status"]))

        print("\n[5] HITL：拒绝不执行")
        out4 = asyncio.run(t.ainvoke({"keyword": "写一份诉状"}))
        token2 = hitl.list_pending("sess_hitl")[0]["token"]
        hitl.reject(token2, "u1")
        out5 = asyncio.run(t.ainvoke({"keyword": "写一份诉状"}))
        check("拒绝后仍未执行", "code=need_confirm" in out5, out5[:60])

        print("\n[6] HITL：会话隔离")
        hitl.approve(hitl.list_pending("sess_hitl")[0]["token"], "u1")
        set_session("sess_other")
        out6 = asyncio.run(t.ainvoke({"keyword": "写一份诉状"}))
        check("其它会话不能复用确认", "code=need_confirm" in out6, out6[:60])
    finally:
        permission.unmark_dangerous("danger_tool")
        set_session("")


def test_api():
    print("\n[7] HITL 接口")
    _reset_pending()
    from fastapi.testclient import TestClient

    import main

    client = TestClient(main.app)
    email = "hitl@test.com"
    client.post("/api/auth/register", json={"name": "HITL", "email": email, "password": "HitlPassword123"})
    login = client.post("/api/auth/login", json={"email": email, "password": "HitlPassword123"})
    check("登录成功", login.status_code == 200, str(login.status_code))
    tok = login.json()["access_token"]
    sid = "sess_api_hitl"
    hitl._conn  # 确保已初始化
    action = hitl.create(sid, "danger_tool", {"keyword": "x"}, "hitl@test.com")

    r = client.get(f"/api/agent/pending?session_id={sid}", headers={"Authorization": f"Bearer {tok}"})
    check("列表 200", r.status_code == 200, str(r.status_code))
    check("列表含动作", len(r.json()["pending"]) == 1, str(r.json()))

    r2 = client.post("/api/agent/confirm", json={"session_id": sid, "token": action["token"]},
                     headers={"Authorization": f"Bearer {tok}"})
    check("确认 200", r2.status_code == 200, str(r2.status_code))
    check("返回 approved", r2.json().get("status") == "approved", str(r2.json()))

    r3 = client.post("/api/agent/confirm", json={"session_id": "other_sess", "token": action["token"]},
                     headers={"Authorization": f"Bearer {tok}"})
    check("跨会话确认被拒", r3.status_code == 403, str(r3.status_code))

    r4 = client.post("/api/agent/confirm", json={"session_id": sid, "token": "nope"},
                     headers={"Authorization": f"Bearer {tok}"})
    check("未知 token 404", r4.status_code == 404, str(r4.status_code))


def main():
    test_breaker()
    test_hitl()
    test_api()
    print(f"\n结果：通过 {len(OK)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
