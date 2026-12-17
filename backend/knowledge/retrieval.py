"""三种检索策略：纯向量 / BM25 / RRF 混合 / 混合+重排。

设计意图：每个策略都返回**同一套 doc dict**（id/text/metadata/score），
这样评测脚本只比"排名里有没有标准答案"，不会因为返回结构不同而算错。

用法（作为库）：
    from knowledge import retrieval
    r = retrieval.Retriever()
    hits = r.search("违约金太高能降低吗", mode="hybrid", top_k=10)
"""
import hashlib
import os
import pickle
from typing import Any, Dict, List, Optional, Tuple

from knowledge import corpus

DATA_DIR = corpus.KNOWLEDGE_DIR
BM25_CACHE = os.path.join(DATA_DIR, "bm25_cache.pkl")


# ------------------------------------------------------------------ 语料
def load_index_docs(status: str = "", dedupe: bool = True) -> List[Dict[str, Any]]:
    """索引语料。默认按 (法律, 条号) 去重 → 每部法每个条号只保留当前版本一条。

    status 传 "现行有效" 只用于"额外收紧"；默认不传，因为上游状态字段不可靠
    （刑法未修正条文被标成"已被修改"，一过滤就丢半部法）。
    """
    docs = corpus.load_corpus()
    if status:
        docs = [d for d in docs if status in str(d.get("metadata", {}).get("status", ""))]
    if dedupe:
        docs = corpus.dedupe_docs(docs)
    return docs


# ------------------------------------------------------------------ BM25
_HAS_BM25S = False
try:  # bm25s 用 scipy 稀疏矩阵，比 rank_bm25 的 Python 全量扫描快 1~2 个数量级
    import bm25s as _bm25s

    _HAS_BM25S = True
except Exception:  # pragma: no cover
    _bm25s = None


class BM25Retriever:
    """BM25 检索。优先用 bm25s（稀疏矩阵），不可用时回退 rank_bm25。

    两者公式一致（k1=1.5, b=0.75），换实现只改"怎么算"，不改"算出来是什么"，
    所以对 RRF（只看排名）完全透明。
    """

    def __init__(self, docs: Optional[List[Dict[str, Any]]] = None):
        import jieba

        self.docs = docs or load_index_docs()
        self.ids = [d["id"] for d in self.docs]
        self.backend = "bm25s" if _HAS_BM25S else "rank_bm25"

        key = self._cache_key()
        cached = self._load_tokens(key)
        if cached:
            self.tokens = cached
        else:
            jieba.setLogLevel(60)
            self.tokens = [list(jieba.lcut_for_search(d["text"])) for d in self.docs]
            self._save_tokens(key, self.tokens)

        if _HAS_BM25S:
            t0 = __import__("time").perf_counter()
            self._r = _bm25s.BM25(k1=1.5, b=0.75)
            self._r.index(self.tokens, show_progress=False)
            self.build_sec = __import__("time").perf_counter() - t0
        else:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi(self.tokens)
            self.build_sec = 0.0

    def _cache_key(self) -> str:
        mtime = os.path.getmtime(corpus.LAWS_JSONL) if os.path.exists(corpus.LAWS_JSONL) else 0
        raw = f"{len(self.docs)}:{mtime}"
        return hashlib.md5(raw.encode()).hexdigest()[:12]

    def _load_tokens(self, key: str):
        try:
            with open(BM25_CACHE, "rb") as f:
                obj = pickle.load(f)
            if obj.get("key") == key and obj.get("n") == len(self.docs):
                return obj["tokens"]
        except Exception:
            pass
        return None

    def _save_tokens(self, key: str, tokens):
        try:
            with open(BM25_CACHE, "wb") as f:
                pickle.dump({"key": key, "n": len(self.docs), "tokens": tokens}, f)
        except Exception:
            pass

    def search(self, query: str, top_k: int = 20) -> List[Tuple[int, float]]:
        """返回 [(doc_index, score)]，按分数降序。"""
        import heapq

        import jieba

        q = list(jieba.lcut_for_search(query))
        if _HAS_BM25S:
            idx, scores = self._r.retrieve([q], k=top_k, show_progress=False, sorted=True)
            return [(int(i), float(s)) for i, s in zip(idx[0].tolist(), scores[0].tolist())]
        scores = self._bm25.get_scores(q)
        # heapq.nlargest 是 O(N)，比全排序的 O(N log N) 快
        order = heapq.nlargest(top_k, range(len(scores)), key=scores.__getitem__)
        return [(i, float(scores[i])) for i in order]


# ------------------------------------------------------------------ 融合
def rrf_fuse(
    rankings: List[List[str]],
    k: int = 60,
    top_k: int = 20,
    weights: Optional[List[float]] = None,
) -> List[Tuple[str, float]]:
    """加权 RRF：score = Σ w_i / (k + rank_i)。只用排名，天然免归一化。

    weights 用来处理"某一路明显更弱"的情况——等权 RRF 会被弱路拖累，
    法律场景里向量通常强于 BM25，常用 (1.0, 0.5)。
    """
    ws = weights or [1.0] * len(rankings)
    agg: Dict[str, float] = {}
    for w, ranked in zip(ws, rankings):
        for rank, doc_id in enumerate(ranked, start=1):
            agg[doc_id] = agg.get(doc_id, 0.0) + w / (k + rank)
    return sorted(agg.items(), key=lambda x: -x[1])[:top_k]


# ------------------------------------------------------------------ 重排
class Reranker:
    def __init__(self, model_name: Optional[str] = None):
        from sentence_transformers import CrossEncoder

        self.model_name = model_name or os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
        device = os.getenv("RERANKER_DEVICE", "cpu")
        self.model = CrossEncoder(self.model_name, device=device)

    def rerank(self, query: str, docs: List[Dict[str, Any]], top_k: int = 10) -> List[Dict[str, Any]]:
        if not docs:
            return []
        pairs = [(query, d["text"][:512]) for d in docs]
        scores = self.model.predict(pairs)
        out = []
        for d, s in zip(docs, scores):
            d = dict(d)
            d["score"] = float(s)
            out.append(d)
        return sorted(out, key=lambda x: -x["score"])[:top_k]


# ------------------------------------------------------------------ 统一入口
class Retriever:
    def __init__(
        self,
        docs: Optional[List[Dict[str, Any]]] = None,
        vector_weight: float = 1.0,
        bm25_weight: float = 1.0,
        recall_k: int = 30,
    ):
        self.docs = docs or load_index_docs()
        self.by_id = {d["id"]: d for d in self.docs}
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.recall_k = recall_k
        self._bm25 = None
        self._reranker = None

    @property
    def bm25(self) -> BM25Retriever:
        if self._bm25 is None:
            self._bm25 = BM25Retriever(self.docs)
        return self._bm25

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = Reranker()
        return self._reranker

    # ---- 单路
    def vector(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        return corpus.query(query, top_k=top_k)

    def bm25_search(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        out = []
        for idx, score in self.bm25.search(query, top_k):
            d = dict(self.docs[idx])
            d["score"] = score
            out.append(d)
        return out

    # ---- 多路
    def hybrid(
        self,
        query: str,
        top_k: int = 20,
        rrf_k: int = 60,
        recall_k: Optional[int] = None,
        weights: Optional[Tuple[float, float]] = None,
    ) -> List[Dict[str, Any]]:
        pool = recall_k or max(self.recall_k, top_k)
        w = weights or (self.vector_weight, self.bm25_weight)
        vec = self.vector(query, top_k=pool)
        bm = self.bm25_search(query, top_k=pool)
        fused = rrf_fuse(
            [[h["id"] for h in vec], [h["id"] for h in bm]],
            k=rrf_k,
            top_k=top_k,
            weights=list(w),
        )
        out = []
        for doc_id, score in fused:
            d = self.by_id.get(doc_id) or next((h for h in vec + bm if h["id"] == doc_id), None)
            if d is None:
                continue
            d = dict(d)
            d["score"] = score
            out.append(d)
        return out

    def hybrid_rerank(
        self,
        query: str,
        top_k: int = 10,
        recall_k: int = 50,
        weights: Tuple[float, float] = (1.0, 0.5),
    ) -> List[Dict[str, Any]]:
        """先"宽召回"（RRF 池 50）再"精排"（cross-encoder），是检索系统的标准配方。

        注意：如果候选池本身没召回正确条文，重排也救不回来——
        所以池子要比最终 top_k 大得多。
        """
        cand = self.hybrid(query, top_k=recall_k, recall_k=recall_k, weights=weights)
        return self.reranker.rerank(query, cand, top_k=top_k)

    def vector_rerank(self, query: str, top_k: int = 10, recall_k: int = 50) -> List[Dict[str, Any]]:
        """只向量召回 + 重排：用来单独观察 rerank 的增益（不含 BM25）。"""
        cand = self.vector(query, top_k=recall_k)
        return self.reranker.rerank(query, cand, top_k=top_k)

    def score_fusion(
        self,
        query: str,
        top_k: int = 20,
        alpha: float = 0.7,
        pool: int = 100,
    ) -> List[Dict[str, Any]]:
        """分数级融合（min-max 归一化后加权），对比 RRF 的排名级融合。

        RRF 只看排名，当某一路（BM25）整体很弱时会把弱路的高位文档抬进前列；
        分数融合能保留"这一路到底有多确信"的信息。
        """
        vec = self.vector(query, top_k=pool)
        bm = self.bm25_search(query, top_k=pool)

        def _norm(hits):
            if not hits:
                return {}
            lo, hi = min(h["score"] for h in hits), max(h["score"] for h in hits)
            span = (hi - lo) or 1.0
            return {h["id"]: (h["score"] - lo) / span for h in hits}

        nv, nb = _norm(vec), _norm(bm)
        fused: Dict[str, float] = {}
        for i, s in nv.items():
            fused[i] = fused.get(i, 0.0) + alpha * s
        for i, s in nb.items():
            fused[i] = fused.get(i, 0.0) + (1 - alpha) * s

        ranked = sorted(fused.items(), key=lambda x: -x[1])[:top_k]
        out = []
        for doc_id, score in ranked:
            d = self.by_id.get(doc_id)
            if d is None:
                continue
            d = dict(d)
            d["score"] = score
            out.append(d)
        return out

    # ---- 改写
    def rewrite_vector(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """只用改写后的检索式（对照用，实际部署不建议单用）。"""
        from knowledge import query_rewrite

        q2, _ = query_rewrite.rewrite(query)
        return self.vector(q2, top_k=top_k)

    def rewrite_hybrid(self, query: str, top_k: int = 10, pool: int = 50) -> List[Dict[str, Any]]:
        """原句 + 改写句 双路召回，RRF 融合。改写跑偏时原句能兜底。"""
        from knowledge import query_rewrite

        q2, _ = query_rewrite.rewrite(query)
        a = self.vector(query, top_k=pool)
        b = self.vector(q2, top_k=pool)
        fused = rrf_fuse([[h["id"] for h in a], [h["id"] for h in b]], k=60, top_k=top_k)
        out = []
        for doc_id, score in fused:
            d = self.by_id.get(doc_id) or next((h for h in a + b if h["id"] == doc_id), None)
            if d is None:
                continue
            d = dict(d)
            d["score"] = score
            out.append(d)
        return out

    def search(self, query: str, mode: str = "hybrid", top_k: int = 10) -> List[Dict[str, Any]]:
        if mode == "vector":
            return self.vector(query, top_k=top_k)
        if mode == "bm25":
            return self.bm25_search(query, top_k=top_k)
        if mode == "hybrid":
            return self.hybrid(query, top_k=top_k)
        if mode == "hybrid_rerank":
            return self.hybrid_rerank(query, top_k=top_k)
        if mode == "vector_rerank":
            return self.vector_rerank(query, top_k=top_k)
        if mode == "score_fusion":
            return self.score_fusion(query, top_k=top_k)
        if mode == "rewrite_vector":
            return self.rewrite_vector(query, top_k=top_k)
        if mode == "rewrite_hybrid":
            return self.rewrite_hybrid(query, top_k=top_k)
        raise ValueError(f"unknown mode: {mode}")
