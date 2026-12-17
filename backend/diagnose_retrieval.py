"""LexHub 检索链路诊断脚本（放到 backend/ 目录下运行）

用途：一次性回答四个问题
  1) 我的 .env 配对了没有（LLM / 得理）
  2) 得理 API 到底是"没配 key"、"认证失败"还是"网络不通"
  3) 本地 Chroma 库建起来没有、能不能检索
  4) 用原项目那 20 条集，检索出来的到底是不是空的（复现 recall=0.0）

用法：
    cd backend
    python diagnose_retrieval.py

不需要改任何源码；只读不写。
"""
import asyncio
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

LINE = "-" * 68


def mask(v):
    if not v:
        return "<空>"
    v = str(v)
    return v[:4] + "*" * max(0, len(v) - 8) + v[-4:] if len(v) > 8 else "***"


def section(title):
    print("\n" + LINE)
    print(title)
    print(LINE)


# ---------------------------------------------------------------- 1. 配置
def check_config():
    section("1. 配置检查")
    try:
        from config import settings

        provider = getattr(settings, "LLM_PROVIDER", "?")
        print(f"LLM_PROVIDER      : {provider}")
        print(f"LLM_MODEL_NAME    : {getattr(settings, 'LLM_MODEL_NAME', '?')}")
        print(f"DELI_APPID        : {mask(getattr(settings, 'DELI_APPID', ''))}")
        print(f"DELI_SECRET       : {mask(getattr(settings, 'DELI_SECRET', ''))}")
        try:
            print(f"API Key 已配置    : {settings.is_api_key_configured()}")
            print(f"当前 base_url     : {settings.get_active_base_url()}")
        except Exception as e:
            print(f"[warn] 读取 provider 配置失败: {e}")
        return settings
    except Exception:
        print("[FAIL] 无法导入 config，确认当前目录是 backend/")
        traceback.print_exc()
        return None


# ---------------------------------------------------------------- 2. 得理
def classify(text):
    """把工具返回的字符串归类，这是原项目最大的可观测性缺陷"""
    if text is None:
        return "None", "工具返回 None"
    t = str(text)
    if "凭据未配置" in t or "未配置" in t:
        return "NO_CREDENTIALS", "没配 APPID/SECRET —— 这就是 recall=0 的最可能原因"
    if "认证失败" in t:
        return "AUTH_FAILED", "401/403，key 无效或额度耗尽"
    if "暂时不可用" in t or "不可用" in t:
        return "UNREACHABLE", "网络/超时/5xx —— 也可能是 no_credentials 被吞成了这句话"
    if "未找到" in t:
        return "EMPTY_RESULT", "请求成功但无结果（关键词太窄）"
    if "返回错误" in t:
        return "API_ERROR", "业务层报错，看 msg"
    if "1." in t or "lawId" in t:
        return "OK", "拿到结果"
    return "UNKNOWN", t[:80]


async def check_deli():
    section("2. 得理 API 连通性（分别测两份重复实现）")
    results = {}

    for mod_name in ("tools.deli_law_tool", "tools.deli_tools"):
        print(f"\n[{mod_name}]")
        try:
            mod = __import__(mod_name, fromlist=["search_law"])
            from harness import tool_service

            out = (await tool_service.invoke("search_law", {"keyword": "劳动合同法"})).to_text()
            kind, why = classify(out)
            results[mod_name] = kind
            print(f"  判定: {kind}  ({why})")
            print(f"  前 200 字: {str(out)[:200]}")
        except Exception as e:
            results[mod_name] = "EXCEPTION"
            print(f"  [EXCEPTION] {type(e).__name__}: {e}")

    if results.get("tools.deli_law_tool") != results.get("tools.deli_tools"):
        print("\n  ⚠️ 两份实现的返回不一致 —— 这正是原 eval 测了废弃代码的证据")
    return results


# ---------------------------------------------------------------- 3. 本地库
def check_local():
    section("3. 本地知识库（Chroma）")
    try:
        import chromadb

        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge", "chroma_db")
        print(f"chroma_db 目录存在: {os.path.isdir(d)}  ({d})")
        if not os.path.isdir(d):
            print("  → 先跑 python knowledge/build_index.py")
            return 0
        client = chromadb.PersistentClient(path=d)
        try:
            col = client.get_collection("legal_knowledge")
        except Exception:
            print("  [FAIL] 找不到集合 legal_knowledge，先建库")
            return 0
        n = col.count()
        print(f"集合 legal_knowledge 条数: {n}")
        if n == 0:
            return 0

        q = "劳动合同到期不续签有补偿吗"
        res = col.query(query_texts=[q], n_results=min(3, n))
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        print(f"\n查询: {q}")
        for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists), 1):
            src = (meta or {}).get("source", "?")
            art = (meta or {}).get("article", "")
            print(f"  {i}. [{src} {art}] dist={dist:.4f}  {doc[:60]}...")
        print("\n提示: dist 是 L2 距离，不是相似度；原代码用 1-dist 当'相关度'是错的")
        return n
    except Exception:
        print("[FAIL] chromadb 不可用或集合读取失败")
        traceback.print_exc()
        return 0


# ---------------------------------------------------------------- 4. 本地 recall
def check_local_recall():
    section("4. 用原 20 条集测【纯本地】检索（复现 0.0）")
    ds = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evals", "datasets", "legal_queries.json")
    if not os.path.exists(ds):
        print("  找不到数据集:", ds)
        return

    with open(ds, "r", encoding="utf-8") as f:
        queries = json.load(f)

    try:
        import chromadb

        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge", "chroma_db")
        client = chromadb.PersistentClient(path=d)
        col = client.get_collection("legal_knowledge")
    except Exception as e:
        print("  跳过：本地库不可用", e)
        return

    hit = 0
    for q in queries:
        try:
            res = col.query(query_texts=[q["query"]], n_results=5)
            docs = (res.get("documents") or [[]])[0]
            metas = (res.get("metadatas") or [[]])[0]
            blob = " ".join(
                [str(x) for x in docs] + [str(m.get("source", "")) + str(m.get("article", "")) for m in metas]
            )
            ok = any(str(e) in blob for e in q["expected_laws"])
            hit += 1 if ok else 0
        except Exception:
            pass

    print(f"  本地 top5 命中法律名比例: {hit}/{len(queries)} = {hit/len(queries):.0%}")
    print("  说明: 这是'法律名级'的粗指标（原项目口径），条文级要精确到 article_no")
    print("  若此值为 0 → 你的语料压根没覆盖这些领域，先灌语料，别调模型")


# ---------------------------------------------------------------- main
async def main():
    print("LexHub 检索链路诊断")
    check_config()
    await check_deli()
    n = check_local()
    if n:
        check_local_recall()

    section("结论怎么读")
    print("""
  A. deli 两份都为 NO_CREDENTIALS  → 你复现了它的 0.0：评估在测空气
  B. deli_law_tool 失败 / deli_tools 成功 → 评估 import 了废弃实现（典型 bug）
  C. 两份都 OK 但本地 recall=0     → 语料没覆盖，灌数据
  D. 本地库条数 < 100              → 你还在用它的 10 条样例，这不是知识库
  E. 全部 OK 且本地 recall 有值     → 可以开始写消融表了
""")


if __name__ == "__main__":
    asyncio.run(main())
