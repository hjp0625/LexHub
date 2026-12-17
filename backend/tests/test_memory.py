"""记忆系统自测（Mem0 式架构）：直接跑，不依赖 pytest。

    python tests/test_memory.py                 # 用 embedding（默认）
    MEMORY_EMBED=0 python tests/test_memory.py  # 只测规则/关键词路径

覆盖：
  1. 工作记忆：token 估算、压缩、预算
  2. Mem0 决策：ADD → NOOP（重复）→ UPDATE（冲突）→ DELETE（否定/遗忘）
  3. 记忆历史：ADD/UPDATE/DELETE 事件可查
  4. 规则抽取
  5. 召回：语义或关键词兜底、scope 隔离
  6. 端到端 6 轮：抽事实、生成摘要、画像注入
  7. 隐私删除
"""
import asyncio
import os
import sys
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory import extractor, long_term, manager, memory_agent, schema, store, working_memory  # noqa: E402

OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + (f"  {detail}" if detail else ""))


def api_token(client, email, password="MemoryPassword123"):
    """注册并登录一个真实用户，返回其令牌（认证中间件会校验用户与会话版本）。"""
    client.post("/api/auth/register", json={"name": "Memory Tester", "email": email, "password": password})
    r = client.post("/api/auth/login", json={"email": email, "password": password})
    if r.status_code != 200:
        return ""
    return r.json()["access_token"]


def test_working_memory():
    print("\n[1] 工作记忆：token 估算与压缩")
    check("中文 token 估算 < 字符数", working_memory.estimate_tokens("劳动合同解除赔偿") < 10)
    msgs = [{"role": "user" if i % 2 == 0 else "assistant",
             "content": f"第{i}轮：我要求赔偿 5 万元，合同是2024年3月签的。"} for i in range(12)]
    recent, summary, st = working_memory.compact(msgs, max_chars=120, keep_recent=4)
    check("压缩后剩近几轮", len(recent) == 4, f"kept={len(recent)}")
    check("生成摘要", bool(summary), (summary or "")[:30])
    check("摘要保留数字", "5" in summary or "2024" in summary)
    ctx = working_memory.build_context(
        system_prompt="你是法律助手", recent_messages=msgs,
        profile_facts={"身份": "外卖员", "所在地": "杭州"},
        retrieval_hits=[{"text": "《劳动合同法》第八十七条 …", "metadata": {"law": "劳动合同法", "article_no": "第八十七条"}}])
    check("档案注入", "外卖员" in ctx["system_suffix"])
    check("证据带编号", "[1]" in ctx["system_suffix"])
    check("预算统计", ctx["stats"]["est_tokens"] > 0)


def test_mem0_decision(user):
    print("\n[2] Mem0 决策：ADD / NOOP / UPDATE / DELETE")
    m = manager.manager

    r1 = m.add("我是一名外卖员，在杭州跑单", user, run_id="s1")
    ev1 = [x["event"] for x in r1["results"]]
    check("首次写入 ADD", "ADD" in ev1, str(ev1))

    r2 = m.add("我是一名外卖员，在杭州跑单", user, run_id="s1")
    ev2 = [x["event"] for x in r2["results"]]
    check("重复表述 NOOP", ev2 and all(e == "NOOP" for e in ev2), str(ev2))

    r3 = m.add("我现在搬到上海了，不在杭州了", user, run_id="s1")
    ev3 = [x["event"] for x in r3["results"]]
    check("冲突表述 UPDATE", "UPDATE" in ev3, str(ev3))

    prof = long_term.profile(user)
    check("画像更新为上海", prof.get("所在地") == "上海", str(prof))

    hist = []
    for item in m.get_all(user):
        hist += m.history(item["id"])
    events = {h["event"] for h in hist}
    check("历史含 ADD", "ADD" in events, str(events))
    check("历史含 UPDATE", "UPDATE" in events, str(events))
    check("历史保留旧值", any((h.get("old_memory") or "").find("杭州") >= 0 for h in hist))

    r4 = m.add("忘掉我住在哪里这件事", user, run_id="s1")
    ev4 = [x["event"] for x in r4["results"]]
    check("遗忘意图 DELETE", "DELETE" in ev4, str(ev4))


def test_extractor():
    print("\n[3] 规则抽取")
    cands = extractor.extract("我是一名外卖员，2024年3月在杭州签了租赁合同，押金5000元")
    keys = {c["metadata"]["key"]: c["memory"].split("：", 1)[-1] for c in cands}
    check("身份", keys.get("身份") == "外卖员", str(keys))
    check("金额", "5000" in keys.get("涉及金额", ""), str(keys))
    check("合同类型", keys.get("合同类型") == "租赁合同", str(keys))
    check("时间", "2024" in keys.get("关键时间", ""), str(keys))
    check("删除意图识别", extractor.is_delete_intent("把这条记忆删掉"))


def test_recall(user):
    print("\n[4] 召回与 scope 隔离")
    manager.manager.add("我被公司拖欠了三个月工资", user, run_id="s2")
    res = long_term.recall(user, "公司不发工资怎么办", top_k=3)
    check("召回有结果", bool(res["facts"]) or bool(res["episodes"]), f"mode={res['mode']}")
    check("mode 合法", res["mode"] in ("semantic", "lexical"), res["mode"])
    check("top1 与欠薪相关", any("工资" in f["value"] or "拖欠" in f["value"] for f in res["facts"]),
          str(res["facts"][:1]))

    other = manager.manager.search("工资", "another_user_xyz", limit=3)
    check("scope 隔离（他人查不到）", other == [], f"{len(other)} 条")


async def test_end_to_end(user, session):
    print("\n[5] 端到端：6 轮对话")
    user = user + "_e2e"
    session = session + "_e2e"
    mem = memory_agent.MemoryAgent(user_id=user, session_id=session)
    turns = ["我是一名外卖员，在杭州跑单", "上个月送餐时被车撞了，对方全责",
             "医疗费花了 8000 元，对方只肯赔 3000", "我想起诉，应该去哪个法院",
             "需要准备哪些证据", "以后回答请用条目式"]
    for i, q in enumerate(turns):
        ctx = mem.build(message=q, history=store.get_messages(session, limit=20), system_prompt="你是法律助手")
        await mem.after_turn(q, f"第{i+1}轮回答：可以主张医疗费、误工费等赔偿。")
        print(f"   轮{i+1}: est_tokens={ctx['stats']['est_tokens']:>4} suffix={len(ctx['system_suffix'])} 字 mode={ctx['memory_mode']}")

    prof = mem.profile()
    check("抽到身份", prof.get("身份") == "外卖员", str(prof))
    check("抽到所在地", prof.get("所在地") == "杭州", str(prof))
    check("抽到金额", any("金额" in k for k in prof), str(prof))
    check("抽到输出偏好", (prof.get("输出偏好") or "").startswith("条目"), str(prof.get("输出偏好")))
    check("短对话预算内不压缩", store.get_summary_state(session) == ("", 0))
    check("会话原文落库", len(store.get_messages(session, limit=50)) >= 12)
    ctx2 = mem.build(message="那误工费怎么算", history=[], system_prompt="你是法律助手")
    check("第二次构建带画像", "外卖员" in ctx2["system_suffix"])
    manager.manager.forget(user)



async def test_dedupe_and_explicit_ops(user, session):
    print("\n[7] 去重、删除意图、显式操作")
    user = user + "_dd"
    session = session + "_dd"
    mem = memory_agent.MemoryAgent(user_id=user, session_id=session)

    # 1) 历史里重复了本轮消息 → build 应该丢掉
    await mem.after_turn("我住在杭州", "好的，记下了。")
    ctx_dup = mem.build(message="我住在杭州",
                        history=[{"role": "user", "content": "我住在杭州"}],
                        system_prompt="你是法律助手")
    # 现在 build 优先用服务端"游标后原文"，客户端重复的历史直接被忽略；
    # 不变量：本轮问题在 chat_history 里只出现一次。
    n_same = sum(1 for m in ctx_dup["chat_history"] if m.get("content") == "我住在杭州")
    check("当前消息不重复", n_same <= 1, f"出现 {n_same} 次")

    # 2) 删除意图必须生效（走 after_turn → manager.add）
    before = mem.profile()
    await mem.after_turn("忘掉我住在哪里这件事", "已为您删除相关记忆。")
    after = mem.profile()
    check("删除前有所在地", "所在地" in before, str(before))
    check("删除后所在地消失", "所在地" not in after, str(after))

    # 3) 显式删除指定记忆
    await mem.after_turn("我是一名程序员", "好的。")
    mems = mem.list_memories()
    check("有可列举的记忆", len(mems) >= 1, f"{len(mems)} 条")
    if mems:
        target = mems[0]["id"]
        r = mem.delete_memory(target)
        check("显式删除指定记忆", r.get("event") == "DELETE", str(r))
        check("列表中已消失", all(m["id"] != target for m in mem.list_memories()))

    # 4) 清空全部长期记忆
    r2 = mem.clear_memories()
    check("清空全部记忆", mem.list_memories() == [], str(r2))

    # 5) 清空会话（不影响长期记忆）
    r3 = mem.clear_session()
    check("清空会话原文", store.get_messages(session, limit=10) == [], str(r3))



async def test_identity_episodes_summary(tag):
    print("\n[8] 身份边界、情景注入、增量摘要")
    user = f"id_user_{tag}"
    m1 = memory_agent.MemoryAgent(user_id=user, session_id=f"id_s1_{tag}")
    await m1.after_turn("我住在杭州，是一名外卖员", "好的，已记录。")

    # 1) 同一登录用户跨会话共享
    m2 = memory_agent.MemoryAgent(user_id=user, session_id=f"id_s2_{tag}")
    check("同用户跨会话可见", m2.profile().get("所在地") == "杭州", str(m2.profile()))

    # 2) 匿名按会话隔离
    a1 = memory_agent.MemoryAgent(user_id="", session_id=f"anon1_{tag}")
    await a1.after_turn("我住在南京", "好的。")
    a2 = memory_agent.MemoryAgent(user_id="", session_id=f"anon2_{tag}")
    check("匿名会话之间隔离", "所在地" not in a2.profile(), str(a2.profile()))
    check("匿名 scope 标记", a1.scope == "anon_session", a1.scope)
    check("登录 scope 标记", m1.scope == "user", m1.scope)

    # 3) 情景记忆注入
    await m1.after_turn("房东不退押金怎么办", "可以依据民法典主张返还押金，并保留转账凭证和聊天记录作为证据使用。")
    ctx = m2.build(message="押金不退怎么办", history=[], system_prompt="你是法律助手")
    check("情景记忆被注入", "相关经历" in ctx["system_suffix"], ctx["system_suffix"][:80])

    # 4) 两次批量压缩之间，摘要和游标保持稳定
    for i in range(working_memory.HISTORY_MAX_MESSAGES // 2):
        await m1.after_turn(f"第{i}轮：我要求赔偿 {i} 万元", "好的，已记录。")
    summary, cursor = store.get_summary_state(m1.session_id)
    check("摘要长度受控", len(summary) <= working_memory.BUDGET["summary"] + 20, str(len(summary)))
    check("摘要游标前进", cursor > 0, str(cursor))

    out = await m1.after_turn("再补充：时间是2024年3月", "好的。")
    summary2, cursor2 = store.get_summary_state(m1.session_id)
    check("预算内复用摘要和游标", (summary2, cursor2) == (summary, cursor), f"{cursor}→{cursor2}")
    check("预算内只追加原文", out["summarized"] == 0, str(out["summarized"]))

    for i in range(working_memory.HISTORY_MAX_MESSAGES // 2):
        await m1.after_turn(f"第二批第{i}轮，补充合同时间", "好的。")
    summary3, cursor3 = store.get_summary_state(m1.session_id)
    check("再次超限时推进游标", cursor3 > cursor2, f"{cursor2}→{cursor3}")
    check("摘要长度持续受控", len(summary3) <= working_memory.BUDGET["summary"], str(len(summary3)))

    m1.clear_memories()
    m1.clear_session()
    m2.clear_session()
    a1.clear_memories()
    a1.clear_session()



def test_session_ownership(tag):
    print("\n[9] 会话归属与清除语义")
    owner = f"owner_{tag}@test.com"
    intruder = f"bad_{tag}@test.com"
    sid = f"own_s_{tag}"

    a = memory_agent.MemoryAgent(user_id=owner, session_id=sid)
    check("创建者登记成功", a.owner_status == "created", a.owner_status)

    # 1) 另一个登录用户打不开
    try:
        memory_agent.MemoryAgent(user_id=intruder, session_id=sid)
        check("他人会话被拒", False, "没有抛异常")
    except PermissionError as e:
        check("他人会话被拒", True, str(e)[:40])

    # 2) 匿名也打不开登录用户的会话
    try:
        memory_agent.MemoryAgent(user_id="", session_id=sid)
        check("匿名读登录会话被拒", False, "没有抛异常")
    except PermissionError:
        check("匿名读登录会话被拒", True)

    # 3) 路由层断言：越权是 403 而不是 500
    from fastapi import HTTPException

    from routers.deps import assert_session_access
    try:
        assert_session_access(sid, intruder)
        check("assert_session_access 抛 403", False)
    except HTTPException as e:
        check("assert_session_access 抛 403", e.status_code == 403, str(e.status_code))

    # 4) 清除语义：删长期记忆不动会话原文
    import asyncio as _aio
    _aio.run(a.after_turn("我住在杭州", "好的。"))
    _aio.run(a.after_turn("房东不退押金", "可以主张返还押金，并保留转账凭证。"))
    n_msg_before = len(store.get_messages(sid, limit=50))
    a.clear_memories()
    check("删长期记忆后记忆为空", a.list_memories() == [])
    check("删长期记忆不动会话原文", len(store.get_messages(sid, limit=50)) == n_msg_before,
          f"{n_msg_before}")

    # 5) 删会话不动长期记忆
    _aio.run(a.after_turn("我住在上海", "好的。"))
    a.clear_session()
    check("删会话后原文为空", store.get_messages(sid, limit=10) == [])
    check("删会话不动长期记忆", len(a.list_memories()) >= 1, str(len(a.list_memories())))

    a.clear_memories()


def test_memory_api(tag):
    print("\n[10] /api/memory 接口")
    try:
        from fastapi.testclient import TestClient
    except Exception as e:  # pragma: no cover
        print("  ⚠️ 跳过（TestClient 不可用）:", e)
        return
    import main

    client = TestClient(main.app)
    sid = f"api_s_{tag}"
    tok_a = api_token(client, f"api_a_{tag}@test.com")
    tok_b = api_token(client, f"api_b_{tag}@test.com")

    r = client.get(f"/api/memory?session_id={sid}", headers={"Authorization": f"Bearer {tok_a}"})
    check("列表接口 200", r.status_code == 200, str(r.status_code))
    check("登录 scope=user", r.json().get("scope") == "user", str(r.json().get("scope")))

    r2 = client.get(f"/api/memory?session_id={sid}", headers={"Authorization": f"Bearer {tok_b}"})
    check("他人访问 403", r2.status_code == 403, str(r2.status_code))

    r3 = client.get(f"/api/memory?session_id={sid}")
    check("匿名不可访问", r3.status_code == 401, str(r3.status_code))

    r4 = client.delete(f"/api/memory?session_id={sid}&scope=long_term",
                       headers={"Authorization": f"Bearer {tok_a}"})
    check("清空长期记忆 200", r4.status_code == 200, str(r4.status_code))
    check("返回 long_term 字段", "long_term" in r4.json(), str(r4.json()))

    r5 = client.delete(f"/api/memory?session_id={sid}&scope=bogus",
                       headers={"Authorization": f"Bearer {tok_a}"})
    check("非法 scope 400", r5.status_code == 400, str(r5.status_code))



async def test_session_key_and_no_dup(tag):
    print("\n[11] 会话键一致性 / 不重复拼旧事实")
    # 1) BaseAgent 的记忆会话键必须等于原始 session_id（与 /api/memory 一致）
    import agents.base_agent as ba
    check("BaseAgent 记忆会话键=原始 id",
          ba.BaseAgent.memory_session_id("abc123") == "abc123",
          ba.BaseAgent.memory_session_id("abc123"))

    user = f"key_user_{tag}"
    sid = f"key_s_{tag}"
    mem = memory_agent.MemoryAgent(user_id=user, session_id=sid)
    await mem.after_turn("我住在杭州", "好的。")

    # 2) 同一事实反复说 8 轮，上下文里只应出现一次
    for _ in range(working_memory.HISTORY_MAX_MESSAGES // 2):
        await mem.after_turn("我住在杭州，是一名外卖员", "好的。")
    ctx = mem.build(message="那我该去哪里起诉", history=[], system_prompt="你是法律助手")
    suffix = ctx["system_suffix"]
    check("档案只出现一次所在地", suffix.count("所在地") <= 1, f"出现 {suffix.count('所在地')} 次")
    check("历史摘要不重复膨胀", len(ctx["summary"]) <= working_memory.BUDGET["summary"] + 20,
          str(len(ctx["summary"])))
    check("摘要里杭州不超过 2 次", ctx["summary"].count("杭州") <= 2, f"{ctx['summary'].count('杭州')} 次")

    # 3) 记忆接口用同一 session_id 能清到聊天原文
    from fastapi.testclient import TestClient
    import main

    client = TestClient(main.app)
    tok = api_token(client, user)
    r = client.delete(f"/api/memory?session_id={sid}&scope=session",
                      headers={"Authorization": f"Bearer {tok}"})
    check("接口清会话 200", r.status_code == 200, str(r.status_code))
    check("聊天原文确实被清掉", store.get_messages(sid, limit=10) == [],
          str(len(store.get_messages(sid, limit=10))))

    # 4) 匿名：接口与聊天看到同一份记忆
    anon_sid = f"anon_s_{tag}"
    am = memory_agent.MemoryAgent(user_id="", session_id=anon_sid)
    await am.after_turn("我在南京送外卖", "好的。")
    check("匿名 chat 写入可见", len(am.list_memories()) >= 1, str(len(am.list_memories())))
    r2 = client.get(f"/api/memory?session_id={anon_sid}")
    check("匿名接口被拒绝", r2.status_code == 401, str(r2.status_code))

    mem.clear_memories()
    am.clear_memories()



async def test_server_side_history_only(tag):
    print("\n[12] 纯服务端历史（忽略客户端）")
    user = f"srv_{tag}"
    sid = f"srv_s_{tag}"
    mem = memory_agent.MemoryAgent(user_id=user, session_id=sid)

    # 1) 新会话：客户端塞历史也不采用
    ctx0 = mem.build(message="你好",
                     history=[{"role": "user", "content": "伪造的历史A"},
                              {"role": "assistant", "content": "伪造的回答B"}],
                     system_prompt="你是法律助手")
    texts = [m.get("content") for m in ctx0["chat_history"]]
    check("新会话不采用客户端历史", texts == [], str(texts))

    # 2) 有服务端原文时，只用服务端的
    await mem.after_turn("我在杭州送外卖", "好的。")
    ctx1 = mem.build(message="那我该去哪起诉",
                     history=[{"role": "user", "content": "伪造的历史C"}],
                     system_prompt="你是法律助手")
    texts1 = " ".join(m.get("content", "") for m in ctx1["chat_history"])
    check("采用服务端原文", "杭州" in texts1, texts1[:40])
    check("不混入客户端伪造内容", "伪造的历史C" not in texts1, texts1[:40])

    # 3) 客户端重复当前消息也不会出现两次（服务端尚未写入）
    ctx2 = mem.build(message="新的问题",
                     history=[{"role": "user", "content": "新的问题"}],
                     system_prompt="你是法律助手")
    n = sum(1 for m in ctx2["chat_history"] if m.get("content") == "新的问题")
    check("当前问题未因客户端重复", n == 0, f"{n} 次")

    mem.clear_memories()
    mem.clear_session()


async def test_prompt_prefix(tag):
    from agents.base_agent import BaseAgent
    from langchain_core.messages import AIMessage, HumanMessage

    mem = memory_agent.MemoryAgent(user_id=f"cache_{tag}", session_id=f"cache_s_{tag}")
    agent = BaseAgent()
    skill = "按指定格式回答，比如 {格式}。"
    first_question, first_answer = "请说明条款。", "这是第一轮回答。"
    await mem.after_turn(first_question, first_answer)

    def format_request(question, evidence):
        ctx = mem.build(question, system_prompt=skill)
        prompt, model_input = agent._build_turn_prompt(ctx, question, evidence)
        history = [
            (HumanMessage if item["role"] == "user" else AIMessage)(content=item["content"])
            for item in ctx["chat_history"]
        ]
        return agent._build_prompt(prompt).format_messages(
            chat_history=history, input=model_input, agent_scratchpad=[],
        )

    request_a = format_request("以后用表格。", "甲法第一条")
    await mem.after_turn("以后用表格。", "好的。")
    request_b = format_request("再问一条。", "乙法第二条")
    check("变化的档案与证据保持在本轮消息尾部",
          "输出偏好：表格" in request_b[-1].content and "乙法第二条" in request_b[-1].content)
    check("跨轮复用系统与已持久化原文前缀", request_a[:-1] == request_b[:len(request_a) - 1])
    check("引用材料只进入本轮请求",
          request_b[-3].content == "以后用表格。"
          and all("甲法第一条" not in item.content for item in request_b))
    check("系统提示中的花括号保持为字面文本", "{格式}" in request_b[0].content)

    for i in range(working_memory.HISTORY_MAX_MESSAGES // 2):
        await mem.after_turn(f"第{i}轮补充合同信息。", "好的。")
    request_c = format_request("再问一条。", "丙法第三条")
    check("压缩后将摘要放在历史之前", "【历史摘要】" in request_c[0].content)
    await mem.after_turn("补充一点。", "好的。")
    request_d = format_request("请继续。", "丁法第四条")
    check("压缩后继续复用新前缀", request_c[:-1] == request_d[:len(request_c) - 1])

    cursor = store.get_summary_state(mem.session_id)[1]
    await mem.after_turn("补充合同附件。" * working_memory.HISTORY_MAX_CHARS, "好的。")
    check("历史字符数超限也会触发压缩", store.get_summary_state(mem.session_id)[1] > cursor)
    mem.clear_memories()
    mem.clear_session()


def test_privacy(user):
    print("\n[6] 隐私删除")
    before = schema.stats()
    n = manager.manager.forget(user)
    after = schema.stats()
    check("记忆被删", after["memories"] < before["memories"], f"{before} → {after}")
    check("历史被删", after["memory_history"] < before["memory_history"], str(n))


def main():
    tag = uuid.uuid4().hex[:8]
    user, session = f"test_user_{tag}", f"test_session_{tag}"
    print(f"测试用户 {user} | embedding={'on' if long_term.EMBED_ENABLED else 'off'}")

    test_working_memory()
    test_mem0_decision(user)
    test_extractor()
    test_recall(user)
    asyncio.run(test_end_to_end(user, session))
    asyncio.run(test_dedupe_and_explicit_ops(user, session))
    asyncio.run(test_identity_episodes_summary(tag))
    test_session_ownership(tag)
    asyncio.run(test_session_key_and_no_dup(tag))
    asyncio.run(test_server_side_history_only(tag))
    asyncio.run(test_prompt_prefix(tag))
    test_memory_api(tag)
    test_privacy(user)

    print(f"\n结果：通过 {len(OK)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
