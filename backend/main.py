import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from routers import auth, chat, contract, docgen, cases, account, labor, compliance, marriage, contract_draft, docgen_v2, contract_compare, proofread, doc_interpret
from routers import agent, nlu, trace_route, memory, agent_actions
from config import settings
from database import init_db, close_db
from harness import warmup
from llm_context import AuthAndLLMContextMiddleware
from user_llm_config import migrate_plaintext_api_keys

# 导入工具模块以触发 Registry 注册
import tools.deli_tools  # noqa: F401
import tools.nlu_tools  # noqa: F401
import tools.knowledge_tool  # noqa: F401
import tools.law_lookup_tool  # noqa: F401


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.validate_runtime()
    await init_db()
    await migrate_plaintext_api_keys()
    # 预热放后台：不阻塞启动，失败也不影响服务
    warmup.start_background()
    yield
    task = getattr(warmup, "_task", None)
    if task is not None and not task.done():
        task.cancel()
    await close_db()


app = FastAPI(
    title="律枢 AI 后端服务",
    description="基于 LangChain + FastAPI 的智能法律咨询后端，集成 Agent Harness、Skills、Memory Agent、多Agent协作审查",
    version="3.0.0",
    lifespan=lifespan,
)

origins = settings.cors_origins

# 顺序很重要：先加认证中间件，再加 CORS，让 CORS 成为最外层，
# 这样 401 响应也带跨域头，预检请求也不会被登录校验拦截。
app.add_middleware(AuthAndLLMContextMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(chat.router)
app.include_router(contract.router)
app.include_router(docgen.router)
app.include_router(cases.router)
app.include_router(account.router)
app.include_router(labor.router)
app.include_router(compliance.router)
app.include_router(marriage.router)
app.include_router(contract_draft.router)
app.include_router(docgen_v2.router)
app.include_router(contract_compare.router)
app.include_router(proofread.router)
app.include_router(doc_interpret.router)
app.include_router(agent.router)
app.include_router(nlu.router)
app.include_router(trace_route.router)
app.include_router(memory.router)
app.include_router(agent_actions.router)


logger = logging.getLogger(__name__)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    # 不把异常文本返回给客户端，避免栈信息、SQL、上游响应或文件路径泄漏。
    logger.exception("未处理异常: %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"code": 500, "message": "服务器内部错误", "detail": ""},
    )


@app.get("/")
async def root():
    return {"message": "律枢 AI 后端服务运行中", "docs": "/docs"}


@app.get("/health")
async def health_check():
    status = warmup.get_status()
    return {"status": "ok", "warmup": status.get("status")}


@app.get("/health/warmup")
async def health_warmup():
    """预热详情：本地/MCP/预取是否完成、耗时、错误。"""
    return warmup.get_status()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=settings.BACKEND_PORT, reload=True)
