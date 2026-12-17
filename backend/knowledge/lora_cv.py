"""第 2 步：5 折交叉验证（LoRA vs zero-shot，同折同集，配对比较）。

流程（每折）：
  1. 全量 1,543 query 按 5 折切分，取 4/5 训练、1/5 测试；
  2. 用 zero-shot 索引为训练集挖硬负例；
  3. LoRA 训练；
  4. 用该折模型重新编码 55,348 条语料，建临时集合；
  5. 在留出的 1/5 上评测（zero-shot 基线用原索引在同一批 query 上评）。
最后报 5 折均值 ± 标准差。

用法（backend/ 目录）：
    python knowledge/lora_cv.py --folds 5 --epochs 3
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowledge import corpus  # noqa: E402

STARD = r"D:\LexAI\stard"
RAW_QUERIES = os.path.join(STARD, "queries.json")
RAW_CORPUS = os.path.join(STARD, "corpus.jsonl")


def load_all():
    items = json.load(open(RAW_QUERIES, encoding="utf-8"))
    qs = [(str(x["query_id"]), x["问题"], [str(g) for g in (x.get("match_id") or [])]) for x in items]
    docs, doc_ids = [], []
    for line in open(RAW_CORPUS, encoding="utf-8"):
        d = json.loads(line)
        body = d["content"].replace("\\n", " ").replace("\n", " ")
        docs.append(f"{d['name']} {body}".strip())
        doc_ids.append(str(d["id"]))
    return qs, doc_ids, docs


def metrics(ranks, gcs):
    n = len(ranks)
    out = {}
    for k in (5, 10, 20, 100):
        out[f"recall@{k}"] = sum(sum(1 for x in r if x <= k) / g for r, g in zip(ranks, gcs)) / n
    out["qhit@100"] = sum(1 for r in ranks if r and r[0] <= 100) / n
    out["mrr@10"] = sum((1.0 / r[0]) if r and r[0] <= 100 and r[0] <= 10 else 0.0 for r in ranks) / n
    return out


def build_collection(model_path, doc_ids, docs, name, batch=64):
    import chromadb
    import numpy as np
    from sentence_transformers import SentenceTransformer

    client = chromadb.PersistentClient(path=corpus.CHROMA_DIR)
    try:
        client.delete_collection(name)
    except Exception:
        pass
    try:
        col = client.create_collection(name, configuration={"hnsw": {"space": "cosine"}})
    except Exception:
        col = client.create_collection(name, metadata={"hnsw:space": "cosine"})

    model = SentenceTransformer(model_path, device="cuda")
    model.max_seq_length = 256
    t0 = time.perf_counter()
    for start in range(0, len(docs), 512):
        part_docs = docs[start:start + 512]
        vecs = model.encode(part_docs, batch_size=batch, normalize_embeddings=True,
                            show_progress_bar=False)
        col.add(ids=doc_ids[start:start + 512], documents=part_docs,
                embeddings=np.asarray(vecs, dtype="float32").tolist())
    build_sec = time.perf_counter() - t0
    return model, col, build_sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--neg-use", type=int, default=4)
    ap.add_argument("--neg-pool", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit-folds", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(corpus.KNOWLEDGE_DIR, "evals", "lora_cv.json"))
    args = ap.parse_args()

    import random

    from knowledge.train_lora import train

    qs, doc_ids, docs = load_all()
    print(f"query {len(qs)}，语料 {len(docs)}")

    idx = list(range(len(qs)))
    random.Random(args.seed).shuffle(idx)
    folds = [idx[i:: args.folds] for i in range(args.folds)]
    n_folds = args.limit_folds or args.folds

    results = []
    for f in range(n_folds):
        test_idx = set(folds[f])
        train_qs = [qs[i] for i in range(len(qs)) if i not in test_idx]
        test_qs = [qs[i] for i in sorted(test_idx)]
        print(f"\n===== fold {f+1}/{n_folds}: train {len(train_qs)} / test {len(test_qs)} =====")

        # 1) zero-shot 基线（原索引）
        ranks, gcs = [], []
        for qid, text, gold in test_qs:
            hits = corpus.query(text, top_k=100)
            ids = [str(h["metadata"].get("stard_id", h["id"])) for h in hits]
            ranks.append([k + 1 for k, i in enumerate(ids) if i in gold])
            gcs.append(len(gold) or 1)
        base = metrics(ranks, gcs)
        print("  zero-shot:", {k: round(v, 4) for k, v in base.items()})

        # 2) 挖硬负例
        triples_path = os.path.join(corpus.KNOWLEDGE_DIR, f"cv_triples_{f}.jsonl")
        doc_text = {i: t for i, t in zip(doc_ids, docs)}
        with open(triples_path, "w", encoding="utf-8") as out:
            for qid, text, gold in train_qs:
                hits = corpus.query(text, top_k=args.neg_pool)
                ids = [str(h["metadata"].get("stard_id", h["id"])) for h in hits]
                negs = [i for i in ids if i not in gold][: args.neg_use]
                pos = [i for i in gold if i in doc_text]
                if not pos or not negs:
                    continue
                out.write(json.dumps({"qid": qid, "query": text,
                                      "pos": [doc_text[i] for i in pos],
                                      "neg": [doc_text[i] for i in negs]},
                                     ensure_ascii=False) + "\n")

        # 3) 训练
        model_dir = os.path.join(corpus.KNOWLEDGE_DIR, f"cv_lora_fold{f}")
        t0 = time.perf_counter()
        train(triples_path, model_dir, epochs=args.epochs, batch=args.batch,
              neg_use=args.neg_use, verbose=False)
        train_sec = time.perf_counter() - t0

        # 4) 建临时索引
        coll = f"cv_fold{f}_tmp"
        model, col, build_sec = build_collection(model_dir, doc_ids, docs, coll)

        # 5) 评测留出集
        ranks, gcs = [], []
        for qid, text, gold in test_qs:
            vec = model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
            res = col.query(query_embeddings=[vec], n_results=100)
            ids = [str(i) for i in res["ids"][0]]
            ranks.append([k + 1 for k, i in enumerate(ids) if i in gold])
            gcs.append(len(gold) or 1)
        lora = metrics(ranks, gcs)
        print("  lora:    ", {k: round(v, 4) for k, v in lora.items()},
              f"| 训练 {train_sec/60:.1f}min 建库 {build_sec/60:.1f}min")

        results.append({"fold": f, "base": base, "lora": lora,
                        "train_sec": train_sec, "build_sec": build_sec})

        # 清理
        try:
            col._client.delete_collection(coll)
        except Exception:
            try:
                import chromadb

                chromadb.PersistentClient(path=corpus.CHROMA_DIR).delete_collection(coll)
            except Exception:
                pass
        del model, col
        import torch

        torch.cuda.empty_cache()

    # 汇总
    keys = ["recall@5", "recall@10", "recall@20", "recall@100", "qhit@100", "mrr@10"]
    def agg(kind, k):
        vals = [r[kind][k] for r in results]
        m = sum(vals) / len(vals)
        sd = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5
        return m, sd

    print(f"\n===== {n_folds} 折汇总 =====")
    print(f"{'指标':<12}{'zero-shot':>20}{'LoRA':>20}{'提升':>10}")
    for k in keys:
        bm, bs = agg("base", k)
        lm, ls = agg("lora", k)
        print(f"{k:<12}{bm:>10.4f}±{bs:.4f}{lm:>13.4f}±{ls:.4f}{(lm-bm)*100:>+9.1f}pt")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"folds": n_folds, "results": results}, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n报告 {args.out}")


if __name__ == "__main__":
    main()
