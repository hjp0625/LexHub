"""启动预热：把冷启动从"第一个用户"挪到"服务启动时"。

三件事，全部可配置、全部失败不影响服务：
  1. 本地检索预热：加载 embedding 模型 + 跑几条查询（免费、必做）；
  2. MCP 会话预热：initialize 一次，省掉首个请求的握手（免费）；
  3. 外部结果预取：把常用法规/案例写进 SQLite 缓存（**消耗积分，默认关闭**）。

开关：
  WARMUP_ENABLED=1        总开关（默认 1）
  WARMUP_LOCAL=1          本地预热（默认 1）
  WARMUP_MCP=1            MCP 会话预热（默认 1）
  WARMUP_DELI=0           外部预取（默认 0，按需打开）
  WARMUP_DELI_LIMIT=5     外部预取条数
  WARMUP_QUERIES=劳动合同法,民法典合同编,...  预取关键词（逗号分隔）
  WARMUP_LOCAL_QUERIES=1  本地预热查询条数（每条会加载一次索引，默认 1）
"""
import asyncio
import os
import time
from typing import Any, Dict, List

DEFAULT_QUERIES = [
    "劳动合同法 违法解除赔偿",
    "民法典 合同编 违约责任",
    "交通事故 赔偿标准",
    "房屋租赁 押金退还",
    "婚姻家庭 财产分割",
]

_STATE: Dict[str, Any] = {
    "status": "pending",       # pending | running | ready | degraded
    "started_at": None,
    "finished_at": None,
    "duration_ms": 0,
    "local": False,
    "mcp": False,
    "prefetched": 0,
    "errors": [],
}
_task = None


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, "1" if default else "0") == "1"


def queries() -> List[str]:
    raw = os.getenv("WARMUP_QUERIES", "")
    if raw.strip():
        return [q.strip() for q in raw.split(",") if q.strip()]
    return list(DEFAULT_QUERIES)


def get_status() -> Dict[str, Any]:
    return dict(_STATE)


async def _warm_local(qs: List[str]) -> None:
    def _do():
        from knowledge import corpus

        corpus.encode(["预热查询"])          # 加载 embedding 模型
        try:
            n = max(1, int(os.getenv("WARMUP_LOCAL_QUERIES", "1")))
        except ValueError:
            n = 1
        for q in qs[:n]:
            try:
                corpus.query(q, top_k=2)     # 预热 Chroma/HNSW
            except Exception:
                pass

    await asyncio.to_thread(_do)


async def _warm_mcp() -> None:
    from tools import deli_mcp

    if not deli_mcp.available():
        return
    await deli_mcp._ensure_session()


async def _prefetch(qs: List[str], limit: int) -> int:
    from tools.deli_tools import deli_law_search_items

    done = 0
    for q in qs[:limit]:
        try:
            items = await deli_law_search_items(q, 3)
            if items:
                done += 1
        except Exception:
            continue
    return done


async def run(force: bool = False) -> Dict[str, Any]:
    """执行预热；返回状态。已 ready 时默认跳过。"""
    global _task
    if not force and _STATE["status"] == "ready":
        return get_status()
    if not _env_bool("WARMUP_ENABLED", True):
        _STATE.update(status="ready", local=False, mcp=False)
        return get_status()

    started = time.time()
    _STATE.update(status="running", started_at=started, errors=[],
                  local=False, mcp=False, prefetched=0)

    qs = queries()

    async def step_local():
        try:
            await _warm_local(qs)
            _STATE["local"] = True
        except Exception as e:  # noqa: BLE001
            _STATE["errors"].append(f"local: {type(e).__name__}: {str(e)[:80]}")

    async def step_mcp():
        try:
            await _warm_mcp()
            _STATE["mcp"] = True
        except Exception as e:  # noqa: BLE001
            _STATE["errors"].append(f"mcp: {type(e).__name__}: {str(e)[:80]}")

    # 本地模型加载与 MCP 握手互不依赖，并发做（冷启动时间接近减半）
    steps = []
    if _env_bool("WARMUP_LOCAL", True):
        steps.append(step_local())
    if _env_bool("WARMUP_MCP", True):
        steps.append(step_mcp())
    if steps:
        await asyncio.gather(*steps, return_exceptions=True)

    if _env_bool("WARMUP_DELI", False):
        try:
            limit = int(os.getenv("WARMUP_DELI_LIMIT", "5"))
        except ValueError:
            limit = 5
        try:
            _STATE["prefetched"] = await _prefetch(qs, limit)
        except Exception as e:  # noqa: BLE001
            _STATE["errors"].append(f"prefetch: {type(e).__name__}: {str(e)[:80]}")

    _STATE["finished_at"] = time.time()
    _STATE["duration_ms"] = int((_STATE["finished_at"] - started) * 1000)
    _STATE["status"] = "degraded" if _STATE["errors"] else "ready"
    return get_status()


def start_background() -> None:
    """在 FastAPI lifespan 里调用：不阻塞启动。"""
    global _task
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        return
    if _task and not _task.done():
        return
    _task = loop.create_task(run())
