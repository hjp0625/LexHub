"""检索质量自检：在 STARD 的 1,543 条真实咨询上抽若干条，逐条看是否命中标准条文。

用法（backend/ 目录，先设好 KB_COLLECTION / KB_CORPUS）：
    python knowledge/check_retrieval.py                    # 默认前 20 条
    python knowledge/check_retrieval.py --limit 50 --topk 3
    python knowledge/check_retrieval.py --miss-only        # 只看没命中的
    python knowledge/check_retrieval.py --offset 200 --limit 20

说明：本脚本只做"人眼可读的自检"；要算 Recall/MRR 用 eval_stard.py。
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowledge import corpus  # noqa: E402

QUERIES = r"D:\LexAI\stard\queries.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--miss-only", action="store_true")
    args = ap.parse_args()

    if not os.path.exists(QUERIES):
        sys.exit(f"[FAIL] 找不到 {QUERIES}，先下载 STARD")

    queries = json.load(open(QUERIES, encoding="utf-8"))[args.offset : args.offset + args.limit]
    print(f"集合 {corpus.COLLECTION} | {len(queries)} 条 query\n")

    hit5 = 0
    for q in queries:
        gold = {str(g) for g in (q.get("match_id") or [])}
        hits = corpus.query(q["问题"], top_k=max(args.topk, 5))
        ids = [str(h["metadata"].get("stard_id", h["id"])) for h in hits]
        rank = next((i + 1 for i, x in enumerate(ids) if x in gold), 0)
        if 1 <= rank <= 5:
            hit5 += 1
        if args.miss_only and rank:
            continue

        print(f"[{q['query_id']}] {q['问题'][:60]}   {'✅ rank=' + str(rank) if rank else '❌ 未命中'}")
        for i, h in enumerate(hits[: args.topk], start=1):
            m = h["metadata"] or {}
            flag = "★" if str(m.get("stard_id", h["id"])) in gold else " "
            print(f"   {flag}{i}. {h['score']:.3f}  {m.get('law','')} {m.get('article_no','')}")
        print()

    print(f"QueryHit@5 = {hit5}/{len(queries)} = {hit5/max(len(queries),1):.0%}")


if __name__ == "__main__":
    main()
