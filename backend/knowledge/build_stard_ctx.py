"""上下文增强分块：给每条法条拼上"法域 + 编/章"再向量化。

背景：法条原文常常缺主语（"当事人可以约定…"），单独向量化时语义不完整。
增强后的文本形如：

    《中华人民共和国民法典》第五百八十五条｜民事｜第三编 合同｜当事人可以约定一方违约时……

来源：
  - 编/章：从本地库 knowledge/data/laws.jsonl 的 metadata.book 补（覆盖 STARD 的 38%，
    但民法典 1260 条全覆盖）
  - 法域：按法律名关键词规则推断（覆盖 100%）

用法（backend/ 目录）：
    python knowledge/build_stard_ctx.py                  # 产出 knowledge/data/stard_ctx.jsonl
    # 再用它建索引：
    #   KB_CORPUS=...stard_ctx.jsonl python knowledge/build_stard_m3.py --collection stard_ctx_m3_v1
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowledge import corpus  # noqa: E402

ART_RE = re.compile(r"(第[一二三四五六七八九十百千零〇\d]+条(?:之[一二三四五六七八九十]+)?)")

# 顺序敏感：先匹配更具体的
DOMAIN_RULES = [
    (("民法典",), "民事"),
    (("刑法",), "刑事"),
    (("刑事诉讼法", "刑事"), "刑事程序"),
    (("民事诉讼法", "民事"), "民事程序"),
    (("行政诉讼法", "行政复议", "行政处罚", "行政许可"), "行政"),
    (("劳动", "工伤", "社保", "社会保险"), "劳动"),
    (("公司", "合伙企业", "企业破产", "票据", "证券", "保险"), "商事"),
    (("专利", "商标", "著作权", "知识产权", "反不正当竞争", "反垄断"), "知识产权"),
    (("婚姻", "家庭", "继承", "收养"), "婚姻家庭"),
    (("合同",), "合同"),
    (("侵权", "赔偿", "人身损害"), "侵权"),
    (("土地", "房产", "不动产", "拆迁", "征收"), "不动产"),
    (("环境", "污染", "生态"), "环境"),
    (("诉讼", "仲裁", "调解", "执行"), "程序"),
    (("解释", "规定", "批复", "答复"), "司法解释"),
    (("条例", "办法", "细则", "决定"), "行政法规"),
]


def norm_law(name: str) -> str:
    return re.sub(r"^中华人民共和国", "", name or "").replace(" ", "")


def split_name(name: str):
    m = None
    for m in ART_RE.finditer(name or ""):
        pass
    if not m:
        return (name or "").strip(), ""
    return name[: m.start()].strip(), m.group(1)


def guess_domain(law: str) -> str:
    for keys, label in DOMAIN_RULES:
        if any(k in law for k in keys):
            return label
    return "其他"


def load_books() -> dict:
    """从本地 laws.jsonl 取 (法律, 条号) → 编/章。"""
    books = {}
    path = os.path.join(corpus.KNOWLEDGE_DIR, "laws.jsonl")
    if not os.path.exists(path):
        return books
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            md = d.get("metadata", {})
            key = (norm_law(md.get("law", "")), md.get("article_no", ""))
            book = (md.get("book") or "").strip()
            if book:
                books[key] = book
    return books


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"D:\LexAI\stard\corpus.jsonl")
    ap.add_argument("--out", default=os.path.join(corpus.KNOWLEDGE_DIR, "stard_ctx.jsonl"))
    args = ap.parse_args()

    books = load_books()
    print(f"本地章信息 {len(books)} 条")

    n, with_book, domain_count = 0, 0, {}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.src, "r", encoding="utf-8") as fin, open(args.out, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            d = json.loads(line)
            law, art = split_name(d.get("name", ""))
            body = d.get("content", "").replace("\\n", " ").replace("\n", " ")
            body = re.sub(r"\s+", " ", body).strip()
            domain = guess_domain(law)
            book = books.get((norm_law(law), art), "")
            if book:
                with_book += 1
            domain_count[domain] = domain_count.get(domain, 0) + 1

            parts = [f"《{law}》{art}", domain]
            if book:
                parts.append(book)
            text = "｜".join(p for p in parts if p) + "｜" + body

            rec = {
                "id": str(d["id"]),
                "text": text,
                "metadata": {
                    "law": law,
                    "article_no": art,
                    "stard_id": int(d["id"]),
                    "domain": domain,
                    "book": book,
                    "source": "stard_ctx",
                    "status": "现行有效",
                },
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1

    print(f"[OK] {n} 条 → {args.out}")
    print(f"     有编/章 {with_book} 条 ({with_book/n:.1%})")
    print(f"     法域分布 Top8: {sorted(domain_count.items(), key=lambda x: -x[1])[:8]}")


if __name__ == "__main__":
    main()
