"""P0 安全回归测试。

运行：
    python tests/test_security_p0.py
"""
import os
import sys
import unittest
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import httpx  # noqa: E402

import main  # noqa: E402
from config import settings  # noqa: E402
from routers import contract_compare, contract_draft, doc_interpret, proofread  # noqa: E402
from user_llm_config import ENC_PREFIX, _memory_configs  # noqa: E402


class SecurityP0Tests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.original_admins = settings.ADMIN_EMAILS
        self.original_provider = settings.LLM_PROVIDER
        settings.LLM_PROVIDER = "deepseek"
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app, raise_app_exceptions=False),
            base_url="http://testserver",
            headers={"Origin": "http://localhost:5173"},
        )
        suffix = uuid.uuid4().hex[:10]
        self.alice = f"alice_{suffix}@example.com"
        self.bob = f"bob_{suffix}@example.com"
        self.password = "CorrectHorse123"
        self.alice_token = await self._register_and_login(self.alice)
        self.bob_token = await self._register_and_login(self.bob)

    async def asyncTearDown(self):
        settings.ADMIN_EMAILS = self.original_admins
        settings.LLM_PROVIDER = self.original_provider
        await self.client.aclose()

    async def _register_and_login(self, email: str) -> str:
        r = await self.client.post(
            "/api/auth/register",
            json={"name": "P0 Tester", "email": email, "password": self.password},
        )
        self.assertEqual(r.status_code, 200, r.text)
        r = await self.client.post(
            "/api/auth/login",
            json={"email": email, "password": self.password},
        )
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()["access_token"]

    @staticmethod
    def _auth(token: str) -> dict:
        return {"Authorization": f"Bearer {token}"}

    async def test_api_requires_login(self):
        for path in ("/api/cases", "/api/account/config", "/api/trace/recent", "/api/memory?session_id=x"):
            r = await self.client.get(path)
            self.assertEqual(r.status_code, 401, f"{path}: {r.status_code}")

        # 登录/注册是唯一的匿名业务入口
        r = await self.client.get("/health")
        self.assertEqual(r.status_code, 200)

        # 旧版把 JWT 放在 query string 的入口不能再被视作已登录
        r = await self.client.get(f"/api/auth/me?token={self.alice_token}")
        self.assertEqual(r.status_code, 401)

        r = await self.client.options(
            "/api/cases",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers.get("access-control-allow-origin"), "http://localhost:5173")

    async def test_old_password_reset_is_gone_and_change_requires_current_password(self):
        r = await self.client.post(
            "/api/auth/reset-password",
            headers=self._auth(self.alice_token),
            json={"email": self.alice, "new_password": "AttackerPassword123"},
        )
        self.assertEqual(r.status_code, 404)

        r = await self.client.post(
            "/api/auth/change-password",
            headers=self._auth(self.alice_token),
            json={"current_password": "WrongPassword", "new_password": "NewPassword123"},
        )
        self.assertEqual(r.status_code, 400)

        r = await self.client.post(
            "/api/auth/change-password",
            headers=self._auth(self.alice_token),
            json={"current_password": self.password, "new_password": "NewPassword123"},
        )
        self.assertEqual(r.status_code, 200, r.text)

        # 修改密码后，旧会话令牌必须失效
        r = await self.client.get("/api/account/config", headers=self._auth(self.alice_token))
        self.assertEqual(r.status_code, 401)

        r = await self.client.post(
            "/api/auth/login", json={"email": self.alice, "password": self.password}
        )
        self.assertEqual(r.status_code, 401)
        r = await self.client.post(
            "/api/auth/login", json={"email": self.alice, "password": "NewPassword123"}
        )
        self.assertEqual(r.status_code, 200)

    async def test_logout_revokes_existing_token(self):
        r = await self.client.post("/api/auth/logout", headers=self._auth(self.alice_token))
        self.assertEqual(r.status_code, 200, r.text)
        r = await self.client.get("/api/account/config", headers=self._auth(self.alice_token))
        self.assertEqual(r.status_code, 401)

    async def test_account_key_is_encrypted_and_never_returned(self):
        secret = "sk-p0-test-secret-12345"
        r = await self.client.put(
            "/api/account/config",
            headers=self._auth(self.alice_token),
            json={"provider": "openai", "llm_api_key": secret, "model_name": "gpt-4o-mini"},
        )
        self.assertEqual(r.status_code, 200, r.text)
        self.assertNotIn(secret, r.text)
        stored = _memory_configs[self.alice]["api_key"]
        self.assertTrue(stored.startswith(ENC_PREFIX))
        self.assertNotIn(secret, stored)

        r = await self.client.get("/api/account/config", headers=self._auth(self.alice_token))
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertNotIn("llm_api_key", body)
        self.assertNotIn(secret, r.text)
        self.assertTrue(body["has_api_key"])
        self.assertTrue(body["api_key_masked"].endswith("2345"))

        # 不能通过 email 查询别人的配置；B 带 email=A 也只能拿到自己的
        r = await self.client.get(
            f"/api/account/config?email={self.alice}",
            headers=self._auth(self.bob_token),
        )
        self.assertEqual(r.status_code, 200)
        self.assertNotEqual(r.json()["provider"], "openai")
        self.assertFalse(r.json()["has_api_key"])

        # 中间件按请求装载用户配置：A 是 openai 个人 Key，B 仍是默认配置
        r_a = await self.client.get("/api/account/check-apikey", headers=self._auth(self.alice_token))
        r_b = await self.client.get("/api/account/check-apikey", headers=self._auth(self.bob_token))
        self.assertEqual(r_a.json()["provider"], "openai")
        self.assertTrue(r_a.json()["has_personal_key"])
        self.assertFalse(r_b.json()["has_personal_key"])
        self.assertEqual(r_b.json()["provider"], "deepseek")

    async def test_cases_are_owner_scoped(self):
        r = await self.client.post(
            "/api/cases",
            headers=self._auth(self.alice_token),
            json={"title": "A 的私密案件", "case_type": "civil"},
        )
        self.assertEqual(r.status_code, 200, r.text)
        case_id = r.json()["id"]

        r = await self.client.get("/api/cases", headers=self._auth(self.bob_token))
        self.assertEqual(r.json()["total"], 0)

        for method in ("get", "delete"):
            r = await getattr(self.client, method)(
                f"/api/cases/{case_id}", headers=self._auth(self.bob_token)
            )
            self.assertEqual(r.status_code, 404, f"{method}: {r.status_code}")

        r = await self.client.get(f"/api/cases/{case_id}", headers=self._auth(self.alice_token))
        self.assertEqual(r.status_code, 200)

    async def test_histories_are_owner_scoped(self):
        proofread._proofread_history_db.append({
            "id": "p0-proofread-a",
            "filename": "a.txt",
            "text_preview": "Alice private text",
            "errors": [],
            "summary": {},
            "created_at": "2026-01-01 00:00:00",
            "user_id": self.alice,
        })
        doc_interpret._interpret_history_db.append({
            "id": "p0-interpret-a",
            "filename": "a.txt",
            "text_preview": "Alice private text",
            "document_type": "法律文书",
            "summary": "",
            "interpretation_score": 70,
            "difficulty_level": "moderate",
            "created_at": "2026-01-01 00:00:00",
            "user_id": self.alice,
        })
        contract_compare._compare_history_db["p0-compare-a"] = {
            "id": "p0-compare-a",
            "original_filename": "a.txt",
            "revised_filename": "b.txt",
            "original_text_preview": "Alice private text",
            "revised_text_preview": "Alice private text",
            "diff_items": [],
            "summary": {},
            "created_at": "2026-01-01 00:00:00",
            "user_id": self.alice,
        }

        list_cases = [
            ("/api/proofread/history", "/api/proofread/history/p0-proofread-a"),
            ("/api/doc-interpret/history", "/api/doc-interpret/history/p0-interpret-a"),
            ("/api/contract-compare/history", "/api/contract-compare/history/p0-compare-a"),
        ]
        for list_path, detail_path in list_cases:
            r = await self.client.get(list_path, headers=self._auth(self.alice_token))
            self.assertEqual(r.status_code, 200, f"{list_path}: {r.text}")
            self.assertIn("p0-", r.text)
            r = await self.client.get(list_path, headers=self._auth(self.bob_token))
            self.assertEqual(r.status_code, 200, f"{list_path}: {r.text}")
            self.assertNotIn("p0-", r.text)
            r = await self.client.get(detail_path, headers=self._auth(self.bob_token))
            self.assertEqual(r.status_code, 404, f"{detail_path}: {r.status_code}")

    async def test_user_templates_are_owner_scoped(self):
        r = await self.client.post(
            "/api/contract-draft/user-templates",
            headers=self._auth(self.alice_token),
            json={"name": "Alice 私有模板", "description": "secret"},
        )
        self.assertEqual(r.status_code, 200, r.text)
        template_id = r.json()["id"]

        r = await self.client.get(
            "/api/contract-draft/user-templates", headers=self._auth(self.bob_token)
        )
        self.assertEqual(r.status_code, 200)
        self.assertNotIn(template_id, r.text)

        r = await self.client.delete(
            f"/api/contract-draft/user-templates/{template_id}",
            headers=self._auth(self.bob_token),
        )
        self.assertEqual(r.status_code, 404)

    async def test_trace_and_platform_stats_are_admin_only(self):
        r = await self.client.get("/api/trace/recent", headers=self._auth(self.alice_token))
        self.assertEqual(r.status_code, 403)

        settings.ADMIN_EMAILS = self.bob
        r = await self.client.get("/api/trace/recent", headers=self._auth(self.bob_token))
        self.assertEqual(r.status_code, 200)
        r = await self.client.get("/api/trace/deli/stats", headers=self._auth(self.bob_token))
        self.assertEqual(r.status_code, 200)

        # 管理员保留邮箱不能自助注册，否则未验证邮箱会变成管理员后门
        reserved = f"reserved_admin_{uuid.uuid4().hex[:8]}@example.com"
        settings.ADMIN_EMAILS = reserved
        r = await self.client.post(
            "/api/auth/register",
            json={"name": "Attacker", "email": reserved, "password": self.password},
        )
        self.assertEqual(r.status_code, 400)

    async def test_production_validation_rejects_default_secrets(self):
        original_env = settings.APP_ENV
        original_secret = settings.SECRET_KEY
        try:
            settings.APP_ENV = "production"
            settings.SECRET_KEY = "your-jwt-secret-key-here"
            with self.assertRaises(RuntimeError):
                settings.validate_runtime()
        finally:
            settings.APP_ENV = original_env
            settings.SECRET_KEY = original_secret


if __name__ == "__main__":
    unittest.main(verbosity=2)
