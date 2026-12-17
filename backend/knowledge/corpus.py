"""LexHub 知识库公共层（v2）

统一三件事，避免"写一个库、读另一个库"的老问题：
  1. 路径与集合名（带版本，换 embedding 模型必须换名字）
  2. embedding 函数（**与对话 LLM 解耦**：DeepSeek 没有 embedding 接口）
  3. 检索入口（cosine 相似度，不再是 1-L2）

环境变量（.env）：
  KB_COLLECTION=legal_knowledge_v2          # 集合名
  EMBEDDING_PROVIDER=dashscope              # dashscope / openai / zhipu
  EMBEDDING_API_KEY=sk-xxx                  # 不填则回退到 DASHSCOPE_API_KEY
  EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
  EMBEDDING_MODEL=text-embedding-v3
  EMBEDDING_DIM=1024
"""
import json
import os
from typing import Any, Dict, Iterator, List, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # backend/

# 让独立运行（python knowledge/xxx.py）也能读到 backend/.env
try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(BASE_DIR, ".env"))
except Exception:
    pass

KNOWLEDGE_DIR = os.path.join(BASE_DIR, "knowledge", "data")
CHROMA_DIR = os.path.join(BASE_DIR, "knowledge", "chroma_db")
# 支持用 KB_CORPUS 指向别的语料文件（例如 STARD 外部评测集），默认用项目自己的法条库
LAWS_JSONL = os.getenv("KB_CORPUS") or os.path.join(KNOWLEDGE_DIR, "laws.jsonl")
LEGACY_SAMPLE = os.path.join(KNOWLEDGE_DIR, "sample_laws.json")
LEGACY_INDEX = os.path.join(KNOWLEDGE_DIR, "index.json")

COLLECTION = os.getenv("KB_COLLECTION", "legal_knowledge_v2")
TOP_K = int(os.getenv("KB_TOP_K", "5"))

EMBEDDING_PROFILES = {
    "local": {
        "base_url": "",
        "model": "BAAI/bge-small-zh-v1.5",
        "dim": 512,
        "key_envs": [],
    },
    "dashscope": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "text-embedding-v3",
        "dim": 1024,
        "key_envs": ["EMBEDDING_API_KEY", "DASHSCOPE_API_KEY"],
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "text-embedding-3-small",
        "dim": 1536,
        "key_envs": ["EMBEDDING_API_KEY", "OPENAI_API_KEY"],
    },
    "zhipu": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model": "embedding-3",
        "dim": 2048,
        "key_envs": ["EMBEDDING_API_KEY", "ZHIPU_API_KEY"],
    },
}


def embedding_config() -> Dict[str, Any]:
    provider = os.getenv("EMBEDDING_PROVIDER", "dashscope").strip().lower()
    prof = EMBEDDING_PROFILES.get(provider, EMBEDDING_PROFILES["dashscope"])
    key = ""
    for env in prof["key_envs"]:
        key = os.getenv(env, "")
        if key:
            break
    return {
        "provider": provider,
        "base_url": os.getenv("EMBEDDING_BASE_URL", prof["base_url"]),
        "model": os.getenv("EMBEDDING_MODEL", prof["model"]),
        "dim": int(os.getenv("EMBEDDING_DIM", str(prof["dim"]))),
        "api_key": key,
    }


def _make_openai_ef(api_key: str, base_url: str, model: str):
    """兼容 chromadb 0.4 / 1.x 两套 OpenAIEmbeddingFunction 签名。"""
    from chromadb.utils import embedding_functions

    attempts = [
        dict(api_key=api_key, api_base=base_url, model_name=model),
        dict(api_key=api_key, api_base=base_url, model_name=model, dimensions=None),
        dict(api_key=api_key, model_name=model),
    ]
    last = None
    for kw in attempts:
        try:
            return embedding_functions.OpenAIEmbeddingFunction(**kw)
        except TypeError as e:  # 参数签名不匹配，换下一个
            last = e
    raise RuntimeError(f"OpenAIEmbeddingFunction 初始化失败: {last}")


# 进程级缓存：embedding 模型和 collection 只初始化一次。
# 原实现每次 query 都 new 一个 embedding function（SentenceTransformer 会重新加载权重，
# 单次检索 ~6s），这里做成单例后首次 ~2s、后续 ~50ms。
_EF = None
_COLL = None
_ENCODER = None


def explicit_embed() -> bool:
    """是否走"自己算 embedding"的路径（默认开）。

    为什么：chromadb 的 embedding_function 每次 add/query 都由它内部调 encode，
    batch 不可控，实测 bge-m3 只跑到 6.7 docs/s；自己控制 batch 能到 ~95 docs/s。
    """
    return os.getenv("KB_EXPLICIT_EMBED", "1") == "1"


def get_encoder():
    """本地 sentence-transformers 模型（进程内单例）。"""
    global _ENCODER
    if _ENCODER is None:
        from sentence_transformers import SentenceTransformer

        cfg = embedding_config()
        _ENCODER = SentenceTransformer(cfg["model"], device=os.getenv("EMBEDDING_DEVICE", "cpu"))
    return _ENCODER


def encode(texts, batch_size: int = 32):
    import numpy as np

    vecs = get_encoder().encode(
        list(texts), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
    )
    return np.asarray(vecs, dtype="float32")


def _build_embedding_function():
    cfg = embedding_config()
    if cfg["provider"] == "local":
        # 本地 sentence-transformers 模型：零成本、离线可跑（EMBEDDING_MODEL 可传本地路径）
        from chromadb.utils import embedding_functions

        device = os.getenv("EMBEDDING_DEVICE", "cpu")
        try:
            return embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=cfg["model"], device=device
            )
        except TypeError:
            return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=cfg["model"])

    if not cfg["api_key"]:
        raise RuntimeError(
            "缺少 embedding key。DeepSeek 的 key 不能用来做向量化，请在 .env 里配置 "
            "EMBEDDING_API_KEY（DashScope/OpenAI/智谱任一），或 EMBEDDING_PROVIDER=local 走本地模型。"
        )
    return _make_openai_ef(cfg["api_key"], cfg["base_url"], cfg["model"])


def get_embedding_function():
    global _EF
    if _EF is None:
        _EF = _build_embedding_function()
    return _EF


def _collection_ef():
    """显式编码模式下建集合不挂 embedding_function（避免 chroma 自己再编一遍）。"""
    if explicit_embed() and embedding_config()["provider"] == "local":
        return None
    return get_embedding_function()


def get_client():
    import chromadb

    return chromadb.PersistentClient(path=CHROMA_DIR)


def _create_collection(client, name: str, ef):
    """优先用新配置 API，回退到 legacy metadata，保证 0.4~1.x 都能建 cosine 集合。"""
    try:
        return client.create_collection(
            name=name,
            embedding_function=ef,
            configuration={"hnsw": {"space": "cosine"}},
        )
    except Exception:
        pass
    try:
        return client.create_collection(
            name=name, embedding_function=ef, metadata={"hnsw:space": "cosine"}
        )
    except Exception:
        return client.create_collection(name=name, embedding_function=ef)


def get_collection(create: bool = False):
    """取集合；create=True 时不存在则创建（只读场景不要 create，避免建出空集合）。"""
    global _COLL
    if _COLL is not None:
        return _COLL
    client = get_client()
    try:
        _COLL = client.get_collection(COLLECTION, embedding_function=_collection_ef())
        return _COLL
    except Exception:
        pass
    try:
        _COLL = client.get_collection(COLLECTION)
        return _COLL
    except Exception:
        if not create:
            return None
        _COLL = _create_collection(client, COLLECTION, _collection_ef())
        return _COLL


def reset_collection():
    global _COLL
    client = get_client()
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    _COLL = _create_collection(client, COLLECTION, _collection_ef())
    return _COLL


# ------------------------------------------------------------------ 语料读取
def _norm_legacy(doc: Dict[str, Any]) -> Dict[str, Any]:
    """把老格式（source/article）转成新格式（law/article_no），让新老数据能共存。"""
    meta = dict(doc.get("metadata") or {})
    if "law" not in meta:
        meta["law"] = meta.get("source", "未知来源")
    if "article_no" not in meta and meta.get("article"):
        meta["article_no"] = meta["article"]
    meta.setdefault("source", "legacy")
    return {"id": doc["id"], "text": doc["text"], "metadata": meta}


def iter_corpus() -> Iterator[Dict[str, Any]]:
    """优先 laws.jsonl（china-law-mcp 导入的全量法条），其次老 JSON。"""
    if os.path.exists(LAWS_JSONL):
        with open(LAWS_JSONL, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
        return
    for path in (LEGACY_SAMPLE, LEGACY_INDEX):
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for doc in json.load(f):
                    yield _norm_legacy(doc)


def load_corpus() -> List[Dict[str, Any]]:
    return list(iter_corpus())


# ------------------------------------------------------------------ 去重
STATUS_PRIORITY = {"现行有效": 0, "已被修改": 1, "历史版本": 2, "已废止": 3}


def norm_law(name: str) -> str:
    import re

    return re.sub(r"^中华人民共和国", "", name or "").replace(" ", "")


def dedupe_docs(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """按 (法律, 条号) 去重，保留"当前版本优先"的那一条。

    为什么必须做：上游库里「刑法」有 745 行 —— 505 条属于旧版整部（status=已被修改），
    240 条是修正案改过的条文（现行有效）。若只留"现行有效"，会把未修正的现行条文
    （如第264条盗窃罪）整条丢掉，检索必然 0 命中。这是口径问题，不是模型问题。
    """
    best: Dict[tuple, tuple] = {}
    for d in docs:
        m = d.get("metadata") or {}
        num = m.get("article_num")
        if num is None:
            continue
        key = (norm_law(m.get("law", "")), num)
        rank = STATUS_PRIORITY.get(str(m.get("status", "")), 9)
        if key not in best or rank < best[key][0]:
            best[key] = (rank, d)
    return [d for _, d in best.values()]


# ------------------------------------------------------------------ 检索
def format_hits(hits: List[Dict[str, Any]], max_chars: int = 500) -> str:
    lines = []
    for i, h in enumerate(hits, 1):
        m = h["metadata"] or {}
        law = m.get("law") or m.get("source", "未知来源")
        art = m.get("article_no") or m.get("article", "")
        tag = f"{law} {art}".strip()
        lines.append(f"{i}. [{tag}] (相似度 {h['score']:.3f})\n{h['text'][:max_chars]}")
    return "\n\n".join(lines)


def query(text: str, top_k: int = None, where: Optional[Dict] = None) -> List[Dict[str, Any]]:
    """向量检索，返回 [{id,text,metadata,score}]，score 为 cosine 相似度（越大越相关）。"""
    col = get_collection(create=False)
    if col is None or col.count() == 0:
        return []
    top_k = top_k or TOP_K
    n = min(top_k, col.count())
    # BGE 系列建议给"短查询"加检索指令，文档侧不加（这是官方用法）
    prefix = os.getenv("KB_QUERY_PREFIX", "")
    qtext = f"{prefix}{text}" if prefix else text
    kwargs = dict(n_results=n)
    if where:
        kwargs["where"] = where
    if explicit_embed() and embedding_config()["provider"] == "local":
        vec = encode([qtext], batch_size=1)[0].tolist()
        kwargs["query_embeddings"] = [vec]
    else:
        kwargs["query_texts"] = [qtext]
    res = col.query(**kwargs)
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]
    ids = (res.get("ids") or [[]])[0]
    hits = []
    for i, doc in enumerate(docs):
        dist = dists[i] if i < len(dists) else None
        hits.append(
            {
                "id": ids[i] if i < len(ids) else f"hit-{i}",
                "text": doc,
                "metadata": metas[i] if i < len(metas) else {},
                # 集合是 cosine 空间：distance = 1 - cosine_similarity
                "score": (1.0 - float(dist)) if dist is not None else 0.0,
            }
        )
    return hits


def clean_metadata(meta: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Chroma 的 metadata 只接受 str/int/float/bool，None 会直接抛 TypeError。

    法条数据里 article_num 可能缺失，这里统一清洗：丢 None、其余转标量。
    """
    out: Dict[str, Any] = {}
    for k, v in (meta or {}).items():
        if v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            out[str(k)] = v
        else:
            out[str(k)] = str(v)
    return out


def upsert_docs(docs: List[Dict[str, Any]], batch: int = 64) -> int:
    """把外部检索结果写回同一个集合（修掉'缓存写 JSON、检索读 Chroma'的老 bug）。"""
    col = get_collection(create=True)
    added = 0
    for start in range(0, len(docs), batch):
        part = docs[start : start + batch]
        try:
            col.upsert(
                ids=[d["id"] for d in part],
                documents=[d["text"] for d in part],
                metadatas=[clean_metadata(d.get("metadata", {})) for d in part],
            )
            added += len(part)
        except Exception:
            continue
    return added
