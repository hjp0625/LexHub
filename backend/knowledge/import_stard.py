"""把 STARD 语料转成本项目的 JSONL 格式，供 build_index_v2 建索引。

STARD 原始：data/corpus.jsonl，每行 {"id":22648,"name":"...第十八条","content":"..."}
转换后：{"id":"22648","text":"《...》第十八条 ...","metadata":{"law","article_no","stard_id","source":"stard"}}

用法（backend/ 目录）：
    python knowledge/import_stard.py
    python knowledge/import_stard.py --src D:/LexAI/stard/corpus.jsonl --out knowledge/data/stard.jsonl
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowledge import corpus  # noqa: E402

ART_RE = re.compile(r"(第[一二三四五六七八九十百千零〇\d]+条(?:之[一二三四五六七八九十]+)?)")


def split_name(name: str):
    """'建筑法第四十八条' → ('建筑法', '第四十八条')"""
    m = None
    for m in ART_RE.finditer(name or ""):
        pass
    if not m:
        return (name or "").strip(), ""
    return name[: m.start()].strip(), m.group(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"D:\LexAI\stard\corpus.jsonl")
    ap.add_argument("--out", default=os.path.join(corpus.KNOWLEDGE_DIR, "stard.jsonl"))
    args = ap.parse_args()

    if not os.path.exists(args.src):
        sys.exit(f"[FAIL] 找不到 {args.src}")

    n, no_art = 0, 0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.src, "r", encoding="utf-8") as fin, open(args.out, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            law, art = split_name(d.get("name", ""))
            if not art:
                no_art += 1
            # STARD 的 content 里有字面量 "\n"（两个字符），会污染分词和向量，先清掉
            body = d.get("content", "")
            body = body.replace("\\n", " ").replace("\n", " ").replace("\\t", " ").strip()
            body = re.sub(r"\s+", " ", body)
            text = f"《{law}》{art} {body}"
            rec = {
                "id": str(d["id"]),  # 直接用 STARD 的 id，评测时按 match_id 精确匹配
                "text": text,
                "metadata": {
                    "law": law,
                    "article_no": art,
                    "stard_id": int(d["id"]),
                    "source": "stard",
                    "status": "现行有效",
                },
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1

    print(f"[OK] 写出 {n} 条 → {args.out}")
    print(f"     条号解析失败 {no_art} 条（一般是总则/附则类标题）")


if __name__ == "__main__":
    main()
