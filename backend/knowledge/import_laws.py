"""把 china-law-mcp 的 laws.db 导入 LexHub 语料（knowledge/data/laws.jsonl）

一条法条 = 一行 JSON：
  {"id":"中华人民共和国劳动合同法-87",
   "text":"《中华人民共和国劳动合同法》第八十七条　……",
   "metadata":{"law":"...","article_no":"第八十七条","article_num":87,
               "book":"...","department":"...","status":"有效","source":"flk"}}

用法（在 backend/ 目录）：
  python knowledge/import_laws.py --db D:/path/laws.db --inspect    # 先看表结构
  python knowledge/import_laws.py --db D:/path/laws.db              # 全量导入
  python knowledge/import_laws.py --db D:/path/laws.db --status 有效
  python knowledge/import_laws.py --db D:/path/laws.db --laws 民法典,劳动合同法,劳动争议

laws.db 从哪来：
  pip install china-law-mcp
  python -c "import china_law_mcp,os;print(os.path.dirname(china_law_mcp.__file__))"
  # 到该目录（含 data/）找 laws.db
"""
import argparse
import json
import os
import re
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowledge import corpus  # noqa: E402

LAW_COLS = ["law_name", "law", "law_title", "title", "name", "flmc"]
ART_COLS = ["article_no", "article_number", "article", "art_no", "twh", "number", "no"]
NUM_COLS = ["article_no_arabic", "article_num", "article_number_arabic", "num", "sort_no"]
TEXT_COLS = ["content", "text", "article_content", "body", "full_text", "ftnr"]
BOOK_COLS = ["book", "chapter", "section", "chapter_name", "bian"]
STATUS_COLS = ["status", "state", "sxx", "timeliness", "effective_status"]
DEPT_COLS = ["department", "dept", "category", "flfg", "law_type", "type"]

CN_NUM = "零一二三四五六七八九十百千两"
ART_RE = re.compile(rf"第([{CN_NUM}\d]+)条")


def _tables(conn):
    cur = conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    return [r[0] for r in cur.fetchall() if not r[0].startswith("sqlite_")]


def _cols(conn, table):
    return [r[1] for r in conn.execute(f'PRAGMA table_info("{table}")').fetchall()]


def _pick(cands, cols):
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c in low:
            return low[c]
    for c in cands:
        for lc, real in low.items():
            if c in lc:
                return real
    return None


def _choose_table(conn, verbose=True):
    best, best_score = None, -1
    for t in _tables(conn):
        cols = _cols(conn, t)
        score = 3 * bool(_pick(TEXT_COLS, cols)) + 2 * bool(_pick(ART_COLS, cols)) + 2 * bool(_pick(LAW_COLS, cols))
        try:
            n = conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
        except Exception:
            n = 0
        score += 1 if n > 100 else 0
        if verbose:
            print(f"  表 {t:<22} 行数≈{n:<7} 列: {', '.join(cols)[:110]}")
        if score > best_score:
            best, best_score = t, score
    return best


def cn2int(s: str) -> int:
    """中文数字 → int：五百八十五=585，八十七=87，一百一十四=114，一千二百五十四=1254。"""
    if s.isdigit():
        return int(s)
    digits = {c: i for i, c in enumerate("零一二三四五六七八九")}
    digits["两"] = 2
    units = {"十": 10, "百": 100, "千": 1000}
    total = section = number = 0
    for ch in s:
        if ch in digits:
            number = digits[ch]
        elif ch in units:
            section += (number or 1) * units[ch]
            number = 0
        elif ch == "万":
            total += (section + number) * 10000
            section = number = 0
    return total + section + number


def normalize_article(raw, text):
    raw = (raw or "").strip()
    m = ART_RE.search(raw) or ART_RE.search(text or "")
    if not m:
        return (raw or None), None
    no = f"第{m.group(1)}条"
    try:
        return no, cn2int(m.group(1))
    except Exception:
        return no, None


def _find_db():
    """自动找 laws.db：当前目录 / backend / site-packages(china_law_mcp) / 下载目录。"""
    import glob
    import site

    here = os.path.dirname(os.path.abspath(__file__))
    cands = [
        os.path.join(os.getcwd(), "laws.db"),
        os.path.join(here, "laws.db"),
        os.path.join(here, "..", "laws.db"),
        os.path.join(here, "..", "..", "laws.db"),
    ]
    roots = []
    try:
        roots += site.getsitepackages()
        roots.append(site.getusersitepackages())
    except Exception:
        pass
    roots.append(os.path.join(sys.prefix, "Lib", "site-packages"))
    for sp in roots:
        cands += glob.glob(os.path.join(sp, "china_law_mcp", "**", "laws.db"), recursive=True)
    home = os.path.expanduser("~")
    for d in ("Downloads", "Documents", "Desktop"):
        cands += glob.glob(os.path.join(home, d, "**", "laws.db"), recursive=True)

    found = []
    for c in cands:
        c = os.path.abspath(c)
        if os.path.exists(c) and c not in found:
            found.append(c)
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="", help="laws.db 路径；不填则自动搜索")
    ap.add_argument("--out", default=corpus.LAWS_JSONL, help="输出 jsonl（默认 knowledge/data/laws.jsonl）")
    ap.add_argument("--status", default="", help="按时效状态过滤，如 有效")
    ap.add_argument("--laws", default="", help="逗号分隔，法律名包含匹配")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--merge", action="store_true", help="与已有 jsonl 合并（按 id 去重）")
    args = ap.parse_args()

    if not args.db:
        found = _find_db()
        if not found:
            sys.exit(
                "[FAIL] 没找到 laws.db。两种办法：\n"
                "  1) pip install china-law-mcp （会自动装进 site-packages）\n"
                "  2) 浏览器下载 https://github.com/THUboran/china-law-mcp 里的 data/laws.db，然后 --db 指过去"
            )
        print("自动发现 laws.db：")
        for i, p in enumerate(found, 1):
            print(f"  {i}. {p}")
        args.db = found[0]
        print(f"使用: {args.db}\n")

    if not os.path.exists(args.db):
        sys.exit(f"[FAIL] 找不到 {args.db}")

    conn = sqlite3.connect(args.db)
    print("表结构扫描：")
    table = _choose_table(conn)
    if not table:
        sys.exit("[FAIL] 没有可用表")
    cols = _cols(conn, table)
    m = {
        "law": _pick(LAW_COLS, cols),
        "article": _pick(ART_COLS, cols),
        "num": _pick(NUM_COLS, cols),
        "text": _pick(TEXT_COLS, cols),
        "book": _pick(BOOK_COLS, cols),
        "status": _pick(STATUS_COLS, cols),
        "dept": _pick(DEPT_COLS, cols),
    }
    print(f"\n选中表: {table}\n字段映射: {m}")
    if not m["text"]:
        sys.exit("[FAIL] 找不到正文列，请按上面的列名改 TEXT_COLS")

    if args.inspect:
        for row in conn.execute(f'SELECT * FROM "{table}" LIMIT 3'):
            print("样例:", str(row)[:300])
        return

    sel = ", ".join(f'"{c}"' for c in cols)
    idx = {c: i for i, c in enumerate(cols)}
    law_filter = [s.strip() for s in args.laws.split(",") if s.strip()]

    rows = conn.execute(f'SELECT {sel} FROM "{table}"').fetchall()
    docs, seen = [], set()
    for r in rows:
        text = str(r[idx[m["text"]]] or "").strip() if m["text"] else ""
        if not text:
            continue
        law = str(r[idx[m["law"]]] or "").strip() if m["law"] else ""
        if law_filter and not any(k in law for k in law_filter):
            continue
        status = str(r[idx[m["status"]]] or "").strip() if m["status"] else ""
        if args.status and status and args.status not in status:
            continue

        art_no, art_num = normalize_article(r[idx[m["article"]]] if m["article"] else "", text)
        # 上游有阿拉伯数字列就直接用（比中文转换更可靠）
        if m["num"]:
            try:
                raw_num = r[idx[m["num"]]]
                if raw_num is not None and str(raw_num).strip().isdigit():
                    art_num = int(str(raw_num).strip())
            except Exception:
                pass
        body = text if text.startswith("《") else f"《{law}》{art_no or ''}　{text}"
        cid = f"{law or 'law'}-{art_num if art_num is not None else (art_no or len(docs))}"
        while cid in seen:
            cid += "_"
        seen.add(cid)

        meta = {"law": law, "source": "flk"}
        if art_no:
            meta["article_no"] = art_no
        if art_num is not None:
            meta["article_num"] = art_num
        if m["book"]:
            meta["book"] = str(r[idx[m["book"]]] or "").strip()
        if status:
            meta["status"] = status
        if m["dept"]:
            meta["department"] = str(r[idx[m["dept"]]] or "").strip()

        docs.append({"id": cid, "text": body, "metadata": meta})
        if args.limit and len(docs) >= args.limit:
            break

    if not docs:
        sys.exit("[FAIL] 过滤后 0 条，检查 --status/--laws")

    if args.merge and os.path.exists(args.out):
        old = {}
        with open(args.out, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    old[d["id"]] = d
        for d in docs:
            old[d["id"]] = d
        docs = list(old.values())

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    laws = {}
    for d in docs:
        laws[d["metadata"]["law"]] = laws.get(d["metadata"]["law"], 0) + 1
    no_art = sum(1 for d in docs if not d["metadata"]["article_no"])
    print(f"\n[OK] 写出 {len(docs)} 条 → {args.out}")
    print(f"     法律 {len(laws)} 部；条号缺失 {no_art} 条")
    print("     条数 Top5:", sorted(laws.items(), key=lambda x: -x[1])[:5])
    print("     抽样:", docs[0]["id"], "|", docs[0]["text"][:60], "...")


if __name__ == "__main__":
    main()
