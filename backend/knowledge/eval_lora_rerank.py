"""第 1 步：LoRA 模型 + reranker，在 STARD dev 上评测。

对比三档：LoRA 单路 / LoRA+RRF(BM25) / LoRA+重排。
用法（backend/ 目录）：
    python knowledge/eval_lora_rerank.py --split dev --rerank-top 30
"""
import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowledge import corpus  # noqa: E402

STARD = r"D:\LexAI\stard"


def norm_law(name):
    return re.sub(r"^中华人民共和国", "", name or "").replace(" ", "")


def load_split(split):
    qmap = {}
    for line in open(os.path.join(STARD, "example", f"{split}.query.txt"), encoding="utf-8"):
        if line.strip():
            qid, text = line.rstrip("\n").split("\t", 1)
            qmap[qid] = text
    qrels = {}
    for line in open(os.path.join(STARD, "example", f"qrels.{split}.tsv"), encoding="utf-8"):
        p = line.strip().split("\t")
        if len(p) < 2:
            continue
        docid = p[2] if len(p) >= 3 and p[1] == "0" else p[1]
        qrels.setdefault(p[0], set()).add(str(docid))
    raw = {str(x["query_id"]): x["问题"] for x in json.load(open(os.path.join(STARD, "queries.json"), encoding="utf-8"))}
    return {q: raw[q] for q in qmap if q in raw}, {q: v for q, v in qrels.items() if q in qmap}


def metrics(ranks, gcs):
    n = len(ranks)
    out = {}
    for k in (5, 10, 20, 100):
        out[f"recall@{k}"] = sum(sum(1 for x in r if x <= k) / g for r, g in zip(ranks, gcs)) / n
    out["qhit@100"] = sum(1 for r in ranks if r and r[0] <= 100) / n
    out["mrr@10"] = sum((1.0 / r[0]) if r and r[0] <= 10 else 0.0 for r in ranks) / n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--pool", type=int, default=100)
    ap.add_argument("--rerank-top", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()

    qmap, qrels = load_split(args.split)
    print(f"{args.split}: {len(qmap)} queries | 集合 {corpus.COLLECTION}")

    # ---- 1) LoRA 单路
    base = {}
    for qid, text in qmap.items():
        hits = corpus.query(text, top_k=args.pool)
        ids = [str(h["metadata"].get("stard_id", h["id"])) for h in hits]
        base[qid] = (ids, [h["text"] for h in hits], qrels.get(qid, set()))

    def score(order_map):
        ranks, gcs = [], []
        for qid in qmap:
            gold = base[qid][2]
            ranks.append([k + 1 for k, i in enumerate(order_map[qid]) if i in gold])
            gcs.append(len(gold) or 1)
        return metrics(ranks, gcs)

    m_vec = score({q: base[q][0] for q in qmap})
    print("LoRA 单路:", {k: round(v, 4) for k, v in m_vec.items()})

    # ---- 2) LoRA + 重排（只重排前 rerank_top）
    from sentence_transformers import CrossEncoder

    ce = CrossEncoder(os.getenv("RERANKER_MODEL"), device=os.getenv("RERANKER_DEVICE", "cuda"),
                      max_length=int(os.getenv("RERANKER_MAX_LEN", "512")))
    t0 = time.perf_counter()
    reranked = {}
    for qid, text in qmap.items():
        ids, texts, _ = base[qid]
        head, tail = ids[: args.rerank_top], ids[args.rerank_top:]
        head_texts = texts[: args.rerank_top]
        scores = ce.predict([(text, t[:512]) for t in head_texts], batch_size=args.batch,
                            show_progress_bar=False)
        order = sorted(range(len(head)), key=lambda x: float(scores[x]), reverse=True)
        reranked[qid] = [head[x] for x in order] + tail
    m_rr = score(reranked)
    print("LoRA + 重排:", {k: round(v, 4) for k, v in m_rr.items()},
          f"（重排耗时 {(time.perf_counter()-t0)/60:.1f} 分钟）")

    out = os.path.join(corpus.KNOWLEDGE_DIR, "evals", f"lora_rerank_{args.split}.json")
    json.dump({"split": args.split, "no_rerank": m_vec, "with_rerank": m_rr},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("报告", out)


if __name__ == "__main__":
    main()
