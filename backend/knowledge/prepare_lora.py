"""为 LoRA 微调准备训练三元组（train split + 硬负例）。

产物 knowledge/data/lora_triples.jsonl，每行：
    {"qid":"347", "query":"...", "pos":["《...》第X条 ..."], "neg":["...", ...]}

硬负例挖法：用当前 zero-shot 索引检索 top-50，排除 gold，取前 7 条。
为什么不用 STARD 自带的 train.negatives.tsv：那是随机负例，太容易，对比学习学不到东西。

用法（KB_COLLECTION 指向 zero-shot 索引）：
    python knowledge/prepare_lora.py                 # train 集
    python knowledge/prepare_lora.py --neg 10
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowledge import corpus  # noqa: E402

STARD = r"D:\LexAI\stard"


def load_qrels(split: str):
    qrels = {}
    path = os.path.join(STARD, "example", f"qrels.{split}.tsv")
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.strip().split("\t")
            if len(p) < 2:
                continue
            docid = p[2] if len(p) >= 3 and p[1] == "0" else p[1]
            qrels.setdefault(p[0], set()).add(str(docid))
    return qrels


def load_qids(split: str):
    path = os.path.join(STARD, "example", f"{split}.query.txt")
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(line.split("\t", 1)[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "dev"])
    ap.add_argument("--neg", type=int, default=7)
    ap.add_argument("--pool", type=int, default=50)
    ap.add_argument("--out", default=os.path.join(corpus.KNOWLEDGE_DIR, "lora_triples.jsonl"))
    args = ap.parse_args()

    raw = {str(x["query_id"]): x["问题"] for x in json.load(open(os.path.join(STARD, "queries.json"), encoding="utf-8"))}
    docs = {}
    for line in open(os.path.join(STARD, "corpus.jsonl"), encoding="utf-8"):
        d = json.loads(line)
        name = d["name"]
        body = d["content"].replace("\\n", " ").replace("\n", " ")
        docs[str(d["id"])] = f"{name} {body}".strip()

    qrels = load_qrels(args.split)
    qids = [q for q in load_qids(args.split) if q in raw and q in qrels]
    print(f"{args.split}: 可用 query {len(qids)} 条，正例 {sum(len(qrels[q]) for q in qids)}")

    n_pos, n_neg, miss = 0, 0, 0
    with open(args.out, "w", encoding="utf-8") as f:
        for i, qid in enumerate(qids):
            q = raw[qid]
            gold = qrels[qid]
            hits = corpus.query(q, top_k=args.pool)
            ids = [str(h["metadata"].get("stard_id", h["id"])) for h in hits]
            negs = [d for d in ids if d not in gold][: args.neg]
            pos = [d for d in gold if d in docs]
            negs = [d for d in negs if d in docs]
            if not pos or not negs:
                miss += 1
                continue
            f.write(json.dumps({
                "qid": qid, "query": q,
                "pos": [docs[d] for d in pos],
                "neg": [docs[d] for d in negs],
            }, ensure_ascii=False) + "\n")
            n_pos += len(pos)
            n_neg += len(negs)
            if (i + 1) % 200 == 0:
                print(f"  {i+1}/{len(qids)}", flush=True)

    total = n_pos + n_neg
    print(f"\n[OK] {args.out}")
    print(f"     样本 {n_pos} 正 + {n_neg} 负 = {total}，跳过 {miss}")
    size = os.path.getsize(args.out) / 1e6
    print(f"     文件 {size:.1f} MB")


if __name__ == "__main__":
    main()
