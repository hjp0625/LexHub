"""为 STARD 建 bge-m3 索引（显式编码，自己控 batch）。

为什么要单独写：chromadb 的 embedding_function 内部调 encode、batch 不可控，
实测 bge-m3 只有 6.7 docs/s；显式编码 + batch 16 能到 ~95 docs/s（10 分钟建完 5.5 万条）。

用法（backend/ 目录）：
    python knowledge/build_stard_m3.py                    # 建 stard_bge_m3_v1
    python knowledge/build_stard_m3.py --limit 500        # 先试通
    python knowledge/build_stard_m3.py --rebuild          # 删了重建
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowledge import corpus  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", default="stard_bge_m3_v1")
    ap.add_argument("--chunk", type=int, default=512, help="每次写入 Chroma 的条数")
    ap.add_argument("--batch", type=int, default=32, help="编码时的 batch")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    cfg = corpus.embedding_config()
    print(f"语料 {corpus.LAWS_JSONL}")
    print(f"模型 {cfg['model']}  dim={cfg['dim']}  device={os.getenv('EMBEDDING_DEVICE')}")
    print(f"集合 {args.collection}  写入块={args.chunk}  编码 batch={args.batch}")

    docs = corpus.load_corpus()
    if args.limit:
        docs = docs[: args.limit]
    print(f"文档 {len(docs)} 条")

    import chromadb

    client = chromadb.PersistentClient(path=corpus.CHROMA_DIR)
    if args.rebuild:
        try:
            client.delete_collection(args.collection)
            print("已删除旧集合")
        except Exception:
            pass
    try:
        col = client.get_collection(args.collection)
        have = col.count()
        print(f"已有 {have} 条，增量续建")
    except Exception:
        try:
            col = client.create_collection(
                args.collection, configuration={"hnsw": {"space": "cosine"}}
            )
        except Exception:
            col = client.create_collection(args.collection, metadata={"hnsw:space": "cosine"})
        have = 0
        print("新建集合（cosine）")

    existing = set()
    if have:
        got = col.get(include=[])
        existing = set(got.get("ids") or [])

    todo = [d for d in docs if d["id"] not in existing]
    print(f"待写入 {len(todo)} 条")

    t0 = time.perf_counter()
    done = 0
    for start in range(0, len(todo), args.chunk):
        part = todo[start : start + args.chunk]
        texts = [d["text"] for d in part]
        vecs = corpus.encode(texts, batch_size=args.batch)
        col.add(
            ids=[d["id"] for d in part],
            documents=texts,
            metadatas=[corpus.clean_metadata(d.get("metadata", {})) for d in part],
            embeddings=vecs.tolist(),
        )
        done += len(part)
        if done % max(args.chunk * 5, 1) < args.chunk or done == len(todo):
            rate = done / max(time.perf_counter() - t0, 1e-6)
            eta = (len(todo) - done) / max(rate, 1e-6) / 60
            print(f"  {done}/{len(todo)}  {rate:.0f} docs/s  剩余约 {eta:.1f} 分钟", flush=True)

    total = col.count()
    print(f"\n完成：集合 {args.collection} 共 {total} 条，用时 {(time.perf_counter()-t0)/60:.1f} 分钟")

    # 冒烟检索
    try:
        hits = corpus.query("劳动合同到期不续签有补偿吗", top_k=3)
        for h in hits:
            print(f"  {h['score']:.3f}  {h['metadata'].get('law','')} {h['metadata'].get('article_no','')}")
    except Exception as e:
        print(f"[warn] 冒烟检索失败: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
