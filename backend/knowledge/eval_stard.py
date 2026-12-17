"""在公开基准 STARD 上跑检索策略对比（外部验证用）

STARD: 1,543 条真实群众咨询 + 55,348 条候选法条（含法律/行政法规/司法解释），条级 gold。
论文 https://arxiv.org/abs/2406.15313 ｜ 仓库 https://github.com/oneal2000/STARD

用法（backend/ 目录，先设好 KB_COLLECTION / KB_CORPUS）：
    python knowledge/eval_stard.py --mode bm25
    python knowledge/eval_stard.py --mode vector
    python knowledge/eval_stard.py --mode vector_rewrite
    python knowledge/eval_stard.py --mode hybrid              # 向量 + BM25 + RRF
    python knowledge/eval_stard.py --mode hybrid_rerank       # RRF 后接 bge-reranker-v2-m3

指标：Recall@k（多 gold 按比例）、QueryHit@k（命中任一）、MRR@10、P50 延迟。
注意：Recall 和 QueryHit 是两回事，报告时必须写清用哪个（STARD 一条 query 平均 1.76 个 gold）。
"""
import argparse
import json
import os
import sys
import time

CORPUS = r"D:\LexAI\stard\corpus.jsonl"
QUERIES = r"D:\LexAI\stard\queries.json"
BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_BM25_CACHE = {}


def load():
    corpus_data = []
    with open(CORPUS, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                corpus_data.append(json.loads(line))
    queries = json.load(open(QUERIES, encoding="utf-8"))
    return corpus_data, queries


def metrics(ranks, gold_counts, ks=(5, 10, 20, 100)):
    out = {}
    n = len(ranks)
    for k in ks:
        rec = 0.0
        for r, gc in zip(ranks, gold_counts):
            got = sum(1 for x in r if x <= k)
            rec += (got / gc) if gc else 0.0
        out[f"recall@{k}"] = rec / n
        out[f"qhit@{k}"] = sum(1 for r in ranks if r and r[0] <= k) / n
    mrr = 0.0
    for r in ranks:
        mrr += (1.0 / r[0]) if r and r[0] <= 10 else 0.0
    out["mrr@10"] = mrr / n
    out["n"] = n
    return out


# ---------------------------------------------------------------- BM25
def get_bm25(corpus_data):
    """复用 knowledge/retrieval.BM25Retriever（优先 bm25s 稀疏矩阵实现）。

    换实现只改"怎么算"，不改 BM25 公式，所以排名应与 rank_bm25 版本几乎一致。
    """
    if "ret" in _BM25_CACHE:
        return _BM25_CACHE["ret"]
    sys.path.insert(0, BACKEND)
    from knowledge.retrieval import BM25Retriever

    t0 = time.perf_counter()
    docs = [{"id": str(c["id"]), "text": c["content"]} for c in corpus_data]
    ret = BM25Retriever(docs)
    print(f"  BM25 backend={ret.backend}  建索引 {ret.build_sec:.1f}s  "
          f"总耗时 {time.perf_counter()-t0:.1f}s", flush=True)
    _BM25_CACHE["ret"] = ret
    return ret


def bm25_top(query, ret, k):
    return [ret.docs[i]["id"] for i, _s in ret.search(query, top_k=k)]


# ---------------------------------------------------------------- 单路
def run_bm25(corpus_data, queries, limit=0, topk=100):
    ret = get_bm25(corpus_data)
    qs = queries[: limit or len(queries)]
    ranks, gcs, lat = [], [], []
    for j, q in enumerate(qs):
        gold = {str(g) for g in (q.get("match_id") or [])}
        t0 = time.perf_counter()
        ids = bm25_top(q["问题"], ret, topk)
        lat.append((time.perf_counter() - t0) * 1000)
        ranks.append([k + 1 for k, i in enumerate(ids) if i in gold])
        gcs.append(len(gold) or 1)
    res = metrics(ranks, gcs)
    res["latency_ms_p50"] = sorted(lat)[len(lat) // 2] if lat else 0
    return res


def run_vector(queries, limit=0, topk=100, rewrite=False):
    sys.path.insert(0, BACKEND)
    from knowledge import corpus, query_rewrite

    qs = queries[: limit or len(queries)]
    ranks, gcs, lat = [], [], []
    for j, q in enumerate(qs):
        gold = {str(g) for g in (q.get("match_id") or [])}
        text = q["问题"]
        if rewrite:
            text, _ = query_rewrite.rewrite(text)
        t0 = time.perf_counter()
        hits = corpus.query(text, top_k=topk)
        lat.append((time.perf_counter() - t0) * 1000)
        ids = [str(h["metadata"].get("stard_id", h["id"])) for h in hits]
        ranks.append([k + 1 for k, i in enumerate(ids) if i in gold])
        gcs.append(len(gold) or 1)
        if (j + 1) % 500 == 0:
            print(f"    检索 {j+1}/{len(qs)}", flush=True)
    res = metrics(ranks, gcs)
    res["latency_ms_p50"] = sorted(lat)[len(lat) // 2] if lat else 0
    return res


# ---------------------------------------------------------------- 融合
def run_hybrid(corpus_data, queries, limit=0, pool=100, topk=100, vw=1.0, bw=1.0):
    sys.path.insert(0, BACKEND)
    from knowledge import corpus
    from knowledge.retrieval import rrf_fuse

    ret = get_bm25(corpus_data)
    qs = queries[: limit or len(queries)]
    ranks, gcs, lat = [], [], []
    for j, q in enumerate(qs):
        gold = {str(g) for g in (q.get("match_id") or [])}
        t0 = time.perf_counter()
        vec_hits = corpus.query(q["问题"], top_k=pool)
        vec_ids = [str(h["metadata"].get("stard_id", h["id"])) for h in vec_hits]
        bm_ids = bm25_top(q["问题"], ret, pool)
        fused = rrf_fuse([vec_ids, bm_ids], k=60, top_k=topk, weights=[vw, bw])
        lat.append((time.perf_counter() - t0) * 1000)
        ranks.append([k + 1 for k, (i, _s) in enumerate(fused) if i in gold])
        gcs.append(len(gold) or 1)
        if (j + 1) % 500 == 0:
            print(f"    融合检索 {j+1}/{len(qs)}", flush=True)
    res = metrics(ranks, gcs)
    res["latency_ms_p50"] = sorted(lat)[len(lat) // 2] if lat else 0
    return res


def run_vector_rerank(queries, limit=0, pool=100, topk=100, batch=4, rerank_top=30):
    """向量召回 pool 个候选 → 只重排前 rerank_top 个 → 其余保持向量顺序。

    当 embedding 明显强于 BM25 时，RRF 会被弱路拖累，直接"向量召回 + 重排"更干净。
    """
    sys.path.insert(0, BACKEND)
    from sentence_transformers import CrossEncoder

    from knowledge import corpus

    model_path = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    device = os.getenv("RERANKER_DEVICE", "cuda")
    print(f"  载入 reranker: {model_path} (device={device})", flush=True)
    ce = CrossEncoder(model_path, device=device, max_length=int(os.getenv("RERANKER_MAX_LEN", "512")))

    qs = queries[: limit or len(queries)]
    ranks, gcs, lat = [], [], []
    for j, q in enumerate(qs):
        gold = {str(g) for g in (q.get("match_id") or [])}
        t0 = time.perf_counter()
        hits = corpus.query(q["问题"], top_k=pool)
        cand = [str(h["metadata"].get("stard_id", h["id"])) for h in hits]
        id2text = {str(h["metadata"].get("stard_id", h["id"])): h["text"] for h in hits}
        head, tail = cand[:rerank_top], cand[rerank_top:]
        if head:
            scores = ce.predict([(q["问题"], id2text.get(i, "")[:512]) for i in head],
                                batch_size=batch, show_progress_bar=False)
            order = sorted(range(len(head)), key=lambda x: float(scores[x]), reverse=True)
            head = [head[x] for x in order]
        ids = (head + tail)[:topk]
        lat.append((time.perf_counter() - t0) * 1000)
        ranks.append([k + 1 for k, i in enumerate(ids) if i in gold])
        gcs.append(len(gold) or 1)
        if (j + 1) % 200 == 0:
            print(f"    重排 {j+1}/{len(qs)}", flush=True)
    res = metrics(ranks, gcs)
    res["latency_ms_p50"] = sorted(lat)[len(lat) // 2] if lat else 0
    res["rerank_top"] = rerank_top
    return res


def run_hybrid_rerank(corpus_data, queries, limit=0, pool=100, topk=100, vw=1.0, bw=1.0, batch=32, rerank_top=30):
    """RRF 融合出 pool 个候选 → 只重排前 rerank_top 个 → 其余保持 RRF 顺序。

    为什么只重排头部：cross-encoder 的成本 ≈ 候选数 × 单对延迟。
    把 100 个全重排在 6G 显存上要 2.6s/query（1,543 条要 1 小时），而 R@5/10/20 只由前 30 决定。
    尾部保持 RRF 顺序，R@100 就等于 hybrid 的 R@100，对比时不会失真。
    """
    sys.path.insert(0, BACKEND)
    from sentence_transformers import CrossEncoder

    from knowledge import corpus
    from knowledge.retrieval import rrf_fuse

    model_path = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    device = os.getenv("RERANKER_DEVICE", "cuda")
    print(f"  载入 reranker: {model_path} (device={device}, max_len={os.getenv('RERANKER_MAX_LEN','512')})", flush=True)
    t0 = time.perf_counter()
    ce = CrossEncoder(model_path, device=device, max_length=int(os.getenv("RERANKER_MAX_LEN", "512")))
    print(f"  reranker 就绪 {time.perf_counter()-t0:.1f}s", flush=True)

    id2text = {str(c["id"]): c["content"] for c in corpus_data}
    ret = get_bm25(corpus_data)
    qs = queries[: limit or len(queries)]
    ranks, gcs, lat = [], [], []
    t_all = time.perf_counter()
    for j, q in enumerate(qs):
        gold = {str(g) for g in (q.get("match_id") or [])}
        t0 = time.perf_counter()
        vec_hits = corpus.query(q["问题"], top_k=pool)
        vec_ids = [str(h["metadata"].get("stard_id", h["id"])) for h in vec_hits]
        bm_ids = bm25_top(q["问题"], ret, pool)
        fused = rrf_fuse([vec_ids, bm_ids], k=60, top_k=pool, weights=[vw, bw])
        cand = [i for i, _ in fused]
        head, tail = cand[:rerank_top], cand[rerank_top:]
        if head:
            pairs = [(q["问题"], id2text.get(i, "")[:512]) for i in head]
            scores = ce.predict(pairs, batch_size=batch, show_progress_bar=False)
            order = sorted(range(len(head)), key=lambda x: float(scores[x]), reverse=True)
            head = [head[x] for x in order]
        ids = (head + tail)[:topk]
        lat.append((time.perf_counter() - t0) * 1000)
        ranks.append([k + 1 for k, i in enumerate(ids) if i in gold])
        gcs.append(len(gold) or 1)
        if (j + 1) % 200 == 0:
            print(f"    重排 {j+1}/{len(qs)}  已用 {time.perf_counter()-t_all:.0f}s", flush=True)
    res = metrics(ranks, gcs)
    res["latency_ms_p50"] = sorted(lat)[len(lat) // 2] if lat else 0
    res["rerank_top"] = rerank_top
    res["pool"] = pool
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="vector",
                    choices=["bm25", "vector", "vector_rewrite", "vector_rerank", "hybrid", "hybrid_rerank"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pool", type=int, default=100, help="融合/重排候选池大小")
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--vw", type=float, default=1.0, help="RRF 向量权重")
    ap.add_argument("--bw", type=float, default=1.0, help="RRF BM25 权重")
    ap.add_argument("--batch", type=int, default=32, help="reranker batch")
    ap.add_argument("--rerank-top", type=int, default=30, help="只重排 RRF 结果的前 N 个")
    args = ap.parse_args()

    print(f"载入 {CORPUS}")
    corpus_data, queries = load()
    print(f"语料 {len(corpus_data)} 条，query {len(queries)} 条")

    if args.mode == "bm25":
        res = run_bm25(corpus_data, queries, limit=args.limit, topk=args.topk)
    elif args.mode in ("vector", "vector_rewrite"):
        print(f"  集合: {os.getenv('KB_COLLECTION')}  corpus: {os.getenv('KB_CORPUS')}")
        res = run_vector(queries, limit=args.limit, topk=args.topk, rewrite=(args.mode == "vector_rewrite"))
    elif args.mode == "vector_rerank":
        res = run_vector_rerank(queries, limit=args.limit, pool=args.pool, topk=args.topk,
                                batch=args.batch, rerank_top=args.rerank_top)
    elif args.mode == "hybrid":
        res = run_hybrid(corpus_data, queries, limit=args.limit, pool=args.pool, topk=args.topk,
                         vw=args.vw, bw=args.bw)
    else:
        res = run_hybrid_rerank(corpus_data, queries, limit=args.limit, pool=args.pool, topk=args.topk,
                                vw=args.vw, bw=args.bw, batch=args.batch, rerank_top=args.rerank_top)

    print(f"\n=== {args.mode} on STARD ===")
    for k in ("recall@5", "recall@10", "recall@20", "recall@100", "qhit@10", "mrr@10"):
        print(f"  {k:<12} {res[k]:.4f}")
    if "latency_ms_p50" in res:
        print(f"  {'p50_latency':<12} {res['latency_ms_p50']:.0f} ms")

    print("\n论文基线: BM25 R@10=0.3943 R@100=0.6493 ｜ Dense-GPT4 R@10=0.5174 ｜ Dense-STARD R@10=0.6061")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evals",
                       f"stard_{args.mode}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"mode": args.mode, "metrics": res, "args": vars(args)},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"报告 {out}")


if __name__ == "__main__":
    main()
