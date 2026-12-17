"""记忆门面：长期记忆 + 工作记忆 + 会话存储。

身份边界（重要）：
  - 登录用户：user_id 来自 JWT（跨会话共享长期记忆），session_id 是会话；
  - 匿名用户：user_id = "anon:<session_id>"（**只在本次会话内有效**，不跨会话、不串用户）。
  没有可信身份时，宁可按会话隔离，也不能把匿名记忆写成全局。

写入唯一入口：after_turn → manager.add()（内部处理 DELETE / ADD / UPDATE / NOOP）。
"""
from typing import Any, Dict, List

from memory import long_term, manager as manager_mod, store, working_memory


class MemoryAgent:
    def __init__(self, user_id: str = "", session_id: str = ""):
        self.session_id = session_id or "default"
        self.authenticated = bool(user_id)
        # 匿名：按会话隔离；登录：跨会话共享
        self.user_id = user_id if self.authenticated else f"anon:{self.session_id}"
        self.manager = manager_mod.manager
        # 会话归属校验：登录用户之间、登录与匿名之间都不能互读会话
        try:
            self.owner_status = store.bind_session(session_id, self.user_id)
        except store.SessionOwnershipError as e:
            raise PermissionError(str(e)) from e

    @property
    def scope(self) -> str:
        return "user" if self.authenticated else "anon_session"

    # ------------------------------------------------------------ 读
    def build(self, message: str, history: List[Dict[str, str]] = None,
              system_prompt: str = "", retrieval_hits: List[Dict[str, Any]] = None,
              with_recall: bool = True) -> Dict[str, Any]:
        # 纯服务端：只信任落库的原文（按摘要游标切）。
        # 客户端传来的 history 一律忽略——它是不可信输入，且可能与已持久化摘要重叠。
        summary, cursor = store.get_summary_state(self.session_id)
        try:
            history_msgs = store.get_messages_after(self.session_id, cursor, limit=50)
        except Exception:
            # 记忆库不可用时宁可没有历史，也不回退到客户端数据
            history_msgs = []

        # 防御：万一本轮消息已落库（重试场景），避免重复
        if history_msgs and message and history_msgs[-1].get("role") == "user" \
                and (history_msgs[-1].get("content") or "").strip() == message.strip():
            history_msgs = history_msgs[:-1]

        facts = long_term.profile(self.user_id)
        recalled = {"mode": "none", "facts": [], "episodes": []}
        if with_recall and message:
            recalled = long_term.recall(self.user_id, message, top_k=3)
            for f in recalled["facts"]:
                facts.setdefault(f["key"], f["value"])
        ctx = working_memory.build_context(
            system_prompt=system_prompt,
            recent_messages=history_msgs,
            compress=False,          # 已按游标切好，别再压一次
            profile_facts=facts,
            retrieval_hits=retrieval_hits,
            summary=summary,
            episodes=recalled.get("episodes", []),
            keep_recent=working_memory.HISTORY_MAX_MESSAGES,
        )
        ctx["system_prompt"] = system_prompt
        ctx["memory_mode"] = recalled["mode"]
        ctx["scope"] = self.scope
        return ctx

    def recall(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        return long_term.recall(self.user_id, query, top_k=top_k)

    def profile(self) -> Dict[str, str]:
        return long_term.profile(self.user_id)

    def list_memories(self, limit: int = 50) -> List[Dict[str, Any]]:
        return self.manager.get_all(self.user_id, limit=limit)

    # ------------------------------------------------------------ 写
    async def after_turn(self, question: str, answer: str,
                         retrieval_hits: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        out: Dict[str, Any] = {"events": [], "summary_chars": 0, "episode_id": None,
                               "summarized": 0}
        store.add_message(self.session_id, "user", question)
        if answer:
            store.add_message(self.session_id, "assistant", answer)

        # 1) 唯一写入入口：删除意图 → DELETE；否则抽取 → 决策 → ADD/UPDATE/NOOP
        res = self.manager.add(question, self.user_id, run_id=self.session_id)
        out["events"] = res.get("results", [])

        # 2) 批量推进摘要：预算内保留原有消息前缀，超限时只压游标后的旧消息。
        summary, cursor = store.get_summary_state(self.session_id)
        new_msgs = store.get_messages_after(self.session_id, cursor, limit=100)
        _, summary, stats = working_memory.compact(
            new_msgs, max_chars=working_memory.HISTORY_MAX_CHARS, prev_summary=summary,
            keep_recent=working_memory.HISTORY_KEEP_RECENT,
            min_messages=working_memory.HISTORY_MAX_MESSAGES,
        )
        if stats["dropped"]:
            to_sum = new_msgs[:stats["dropped"]]
            store.set_summary(self.session_id, summary, last_message_id=to_sum[-1]["id"])
            out["summarized"] = stats["dropped"]
        out["summary_chars"] = len(summary)

        # 3) 情景记忆（删除意图那一轮不记）
        has_delete = any(e.get("event") == "DELETE" for e in out["events"])
        if answer and len(answer) > 20 and not has_delete:
            out["episode_id"] = long_term.remember_episode(
                self.user_id, self.session_id, question, answer,
                meta={"citations": self._citations(retrieval_hits or [])},
            )
        return out

    # ------------------------------------------------------------ 显式操作
    def get_memory(self, memory_id: str) -> Dict[str, Any]:
        item = self.manager.store.get(memory_id)
        return item.to_dict() if item else {}

    def delete_memory(self, memory_id: str) -> Dict[str, Any]:
        """删除单条；越权（不是自己的记忆）直接拒绝。"""
        item = self.manager.store.get(memory_id)
        if not item:
            return {"event": "ERROR", "reason": "not_found"}
        if item.user_id != self.user_id:
            return {"event": "ERROR", "reason": "forbidden"}
        return self.manager.delete(memory_id)

    def update_memory(self, memory_id: str, text: str) -> Dict[str, Any]:
        return self.manager.update(memory_id, text)

    def clear_memories(self) -> Dict[str, int]:
        return self.manager.forget(self.user_id)

    def clear_session(self) -> Dict[str, int]:
        return store.clear_session(self.session_id)

    @staticmethod
    def _citations(hits: List[Dict[str, Any]]) -> List[str]:
        out = []
        for h in hits[:3]:
            m = h.get("metadata") or {}
            tag = f"{m.get('law', '')}{m.get('article_no', '')}".strip()
            if tag:
                out.append(tag)
        return out
