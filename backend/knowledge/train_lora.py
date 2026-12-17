"""bge 系模型的 LoRA 微调（对比学习）。

既可作为脚本跑：
    python knowledge/train_lora.py --epochs 3 --batch 16 --neg-use 4
也可作为库被 CV 脚本调用：
    from knowledge.train_lora import train
    train(triples_path, out_dir, epochs=3, ...)
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowledge import corpus  # noqa: E402

TRIPLES = os.path.join(corpus.KNOWLEDGE_DIR, "lora_triples.jsonl")
OUT_DEFAULT = os.path.join(corpus.KNOWLEDGE_DIR, "bge-m3-lora-stard")


def train(triples_path, out_dir, base_model=None, epochs=3, batch=16, lr=2e-4, r=16,
          alpha=32, dropout=0.05, neg_use=4, max_seq=256, limit=0, verbose=True):
    """训练并导出合并后的 sentence-transformers 模型目录，返回 (out_dir, 训练耗时秒)。"""
    import torch
    from peft import LoraConfig, get_peft_model
    from sentence_transformers import InputExample, SentenceTransformer, losses
    from torch.utils.data import DataLoader

    rows = []
    with open(triples_path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    if limit:
        rows = rows[:limit]

    examples = []
    for row in rows:
        negs = row["neg"][:neg_use]
        for pos in row["pos"]:
            examples.append(InputExample(texts=[row["query"], pos, *negs]))
    if verbose:
        print(f"样本 {len(examples)} 条（{len(rows)} query，负例/条 {neg_use}）")

    model_path = base_model or corpus.embedding_config()["model"]
    t0 = time.perf_counter()
    model = SentenceTransformer(model_path, device="cuda")
    model.max_seq_length = max_seq
    if verbose:
        print(f"模型载入 {time.perf_counter()-t0:.1f}s")

    lora = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=dropout,
        target_modules=["query", "key", "value", "dense"],
        bias="none", task_type="FEATURE_EXTRACTION",
    )
    peft_model = get_peft_model(model[0].auto_model, lora)
    if verbose:
        peft_model.print_trainable_parameters()
    model[0].auto_model = peft_model

    loader = DataLoader(examples, batch_size=batch, shuffle=True, drop_last=len(examples) > batch)
    loss = losses.MultipleNegativesRankingLoss(model, scale=20.0)

    t0 = time.perf_counter()
    model.fit(
        train_objectives=[(loader, loss)],
        epochs=epochs,
        warmup_steps=max(10, int(len(loader) * 0.1 * epochs)),
        optimizer_params={"lr": lr},
        use_amp=True,
        show_progress_bar=verbose,
    )
    train_sec = time.perf_counter() - t0

    merged = peft_model.merge_and_unload()
    model[0].auto_model = merged
    os.makedirs(out_dir, exist_ok=True)
    model.save(out_dir)
    if verbose:
        print(f"训练完成 {train_sec/60:.1f} 分钟，已保存 {out_dir}")
    del model
    return out_dir, train_sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--triples", default=TRIPLES)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--neg-use", type=int, default=4)
    ap.add_argument("--max-seq", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--out", default=OUT_DEFAULT)
    args = ap.parse_args()

    train(args.triples, args.out, base_model=args.base_model, epochs=args.epochs,
          batch=args.batch, lr=args.lr, r=args.r, alpha=args.alpha, dropout=args.dropout,
          neg_use=args.neg_use, max_seq=args.max_seq, limit=args.limit)


if __name__ == "__main__":
    main()
