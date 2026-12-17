"""在 STARD 的 train/dev 切分上评测（微调前后用同一把尺子）。

用法（backend/ 目录，KB_COLLECTION / KB_CORPUS 指向目标索引）：
    python knowledge/eval_split.py --split dev
    python knowledge/eval_split.py --split dev --tag lora
输出 R@5/10/20/100、MRR@10、QueryHit@100。
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowledge import corpus  # noqa: E402

STARD = r"D:\LexAI\stard\example"


def load_split(split: str):
    """返回 (qid -> 原始问题, qid -> gold docid 集合)。

    注意两个坑：
    1. qrels.dev.tsv 是 2 列（qid\tdocid），qrels.train.tsv 是 4 列 TREC 格式（qid\t0\tdocid\t1）；
    2. dev/train.query.txt 里的 query 是**作者做过扩展的**（多个子问题用 "/" 连接），
       和 queries.json 里的原始问题不同。为了让"微调前/后"用同一把尺子，
       统一从 queries.json 取原始问题（qid = query_id）。
    """
    raw_q = {}
    with open(os.path.join(STARD, "..", "queries.json"), encoding="utf-8") as f:
        for item in json.load(f):
            raw_q[str(item["query_id"])] = item["问题"]

    qids = []
    with open(os.path.join(STARD, f"{split}.query.txt"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                qids.append(line.split("\t", 1)[0])

    qrels = {}
    with open(os.path.join(STARD, f"qrels.{split}.tsv"), encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            qid = parts[0]
            docid = parts[2] if len(parts) >= 3 and parts[1] == "0" else parts[1]
            qrels.setdefault(qid, set()).add(str(docid))

    qmap = {qid: raw_q.get(qid, "") for qid in qids if raw_q.get(qid)}
    qrels = {k: v for k, v in qrels.items() if k in qmap}
    return qmap, qrels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "train"])
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    qmap, qrels = load_split(args.split)
    print(f"{args.split}: {len(qmap)} queries, {sum(len(v) for v in qrels.values())} 正例")
    print(f"集合 {corpus.COLLECTION}")

    ranks, gcs, lat = [], [], []
    for qid, text in qmap.items():
        gold = qrels.get(qid, set())
        t0 = time.perf_counter()
        hits = corpus.query(text, top_k=args.topk)
        lat.append((time.perf_counter() - t0) * 1000)
        ids = [str(h["metadata"].get("stard_id", h["id"])) for h in hits]
        ranks.append([k + 1 for k, i in enumerate(ids) if i in gold])
        gcs.append(len(gold) or 1)

    n = len(ranks)
    out = {}
    for k in (5, 10, 20, 100):
        rec = sum(sum(1 for x in r if x <= k) / gc for r, gc in zip(ranks, gcs)) / n
        out[f"recall@{k}"] = rec
        out[f"qhit@{k}"] = sum(1 for r in ranks if r and r[0] <= k) / n
    out["mrr@10"] = sum((1.0 / r[0]) if r and r[0] <= 10 else 0.0 for r in ranks) / n
    out["latency_ms_p50"] = sorted(lat)[len(lat) // 2]
    out["n"] = n

    tag = f" [{args.tag}]" if args.tag else ""
    print(f"\n=== {args.split}{tag} on {corpus.COLLECTION} ===")
    for k in ("recall@5", "recall@10", "recall@20", "recall@100", "qhit@100", "mrr@10"):
        print(f"  {k:<12} {out[k]:.4f}")
    print(f"  p50 latency  {out['latency_ms_p50']:.0f} ms")

    path = os.path.join(corpus.KNOWLEDGE_DIR, "evals",
                        f"split_{args.split}{('_' + args.tag) if args.tag else ''}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump({"split": args.split, "collection": corpus.COLLECTION, "metrics": out},
              open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"报告 {path}")


if __name__ == "__main__":
    main()
