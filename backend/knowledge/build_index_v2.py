"""建/重建 LexHub 向量索引（v2，cosine + 版本化集合 + 对账）

用法（在 backend/ 目录）：
  python knowledge/build_index_v2.py --dry-run          # 只统计语料，不调 embedding
  python knowledge/build_index_v2.py                     # 增量：只补新 id
  python knowledge/build_index_v2.py --rebuild           # 全量重建（换模型/换切法后必须）
  python knowledge/build_index_v2.py --limit 200         # 小样本先试通
  python knowledge/build_index_v2.py --status 有效        # 只灌有效法条

与老 build_index.py 的区别：
  - 集合是 cosine 空间（老代码默认 L2，导致 1-dist 没有物理意义）
  - 集合名带版本（KB_COLLECTION），换 embedding 不会维度冲突
  - embedding 与对话 LLM 解耦（见 knowledge/corpus.py）
  - 建完打印对账（语料数 / 集合数 / 抽样）
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowledge import corpus  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--status", default="", help="只灌 status 含该值的条目，如 有效")
    ap.add_argument("--no-dedupe", action="store_true", help="不按(法律,条号)去重（默认去重，保留当前版本）")
    args = ap.parse_args()

    cfg = corpus.embedding_config()
    print("=" * 62)
    print(f"语料文件 : {corpus.LAWS_JSONL}  (存在: {os.path.exists(corpus.LAWS_JSONL)})")
    print(f"集合名   : {corpus.COLLECTION}")
    print(f"embedding: provider={cfg['provider']} model={cfg['model']} dim={cfg['dim']}")
    print(f"base_url : {cfg['base_url']}  key={'已配置' if cfg['api_key'] else '【缺失】'}")
    print("=" * 62)

    docs = corpus.load_corpus()
    before = len(docs)
    if not args.no_dedupe:
        docs = corpus.dedupe_docs(docs)
        print(f"去重：(法律,条号) 维度 {before} → {len(docs)} 条（保留当前版本）")
    if args.status:
        docs = [d for d in docs if args.status in str(d.get("metadata", {}).get("status", ""))]
        print(f"状态过滤 {args.status} → {len(docs)} 条")
    if args.limit:
        docs = docs[: args.limit]
    if not docs:
        sys.exit("[FAIL] 语料为空：先跑 python knowledge/import_laws.py --db <laws.db>")

    laws = {d["metadata"].get("law", "") for d in docs}
    print(f"语料 {len(docs)} 条，覆盖法律 {len(laws)} 部")

    if args.dry_run:
        print("dry-run：不写库。样例：")
        for d in docs[:3]:
            print("  -", d["id"], "|", d["text"][:70].replace("\n", " "))
        return

    if not cfg["api_key"] and cfg["provider"] != "local":
        sys.exit("[FAIL] 没有 embedding key：请在 .env 配 EMBEDDING_API_KEY，或 EMBEDDING_PROVIDER=local 用本地模型")

    t0 = time.time()
    if args.rebuild:
        print("重建模式：删除旧集合并重新创建 ...")
        col = corpus.reset_collection()
    else:
        col = corpus.get_collection(create=True)
        if col is None:
            sys.exit("[FAIL] 集合不可用")

    existing = set()
    try:
        got = col.get(include=[])
        existing = set(got.get("ids") or [])
    except Exception:
        pass
    todo = [d for d in docs if d["id"] not in existing]
    print(f"已存在 {len(existing)} 条，本次需写入 {len(todo)} 条")

    ok, fail = 0, 0
    for start in range(0, len(todo), args.batch):
        part = todo[start : start + args.batch]
        try:
            col.add(
                ids=[d["id"] for d in part],
                documents=[d["text"] for d in part],
                metadatas=[corpus.clean_metadata(d.get("metadata", {})) for d in part],
            )
            ok += len(part)
        except Exception as e:
            fail += len(part)
            print(f"  [批量失败] {start}-{start+len(part)}: {type(e).__name__}: {str(e)[:180]}")
            if fail >= args.batch * 2:
                sys.exit("[FAIL] 连续失败，先检查 embedding key / 网络 / 余额")
        done = ok + fail
        if done % (args.batch * 5) == 0 or done == len(todo):
            print(f"  进度 {done}/{len(todo)}  用时 {time.time()-t0:.0f}s")

    # 对账
    total = col.count()
    print("-" * 62)
    print(f"写入成功 {ok} 条，失败 {fail} 条")
    print(f"集合 {corpus.COLLECTION} 现有 {total} 条（语料 {len(docs)} 条）")
    if total < len(docs):
        print("⚠️ 集合条数 < 语料条数，检查是否有失败批次")

    # 抽样自检
    try:
        sample = col.get(limit=2, include=["documents", "metadatas"])
        for i, _ in enumerate(sample.get("ids", [])):
            meta = (sample.get("metadatas") or [])[i]
            print(f"  抽样: {sample['ids'][i]} | {str(meta)[:90]}")
    except Exception:
        pass

    # 冒烟检索（会调用一次 embedding）
    try:
        hits = corpus.query("劳动合同到期不续签有补偿吗", top_k=3)
        print("冒烟检索 top3:")
        for h in hits:
            print(f"  {h['score']:.3f}  {h['metadata'].get('law','')} {h['metadata'].get('article_no','')}")
    except Exception as e:
        print(f"[warn] 冒烟检索失败: {type(e).__name__}: {e}")

    print(f"完成，用时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
