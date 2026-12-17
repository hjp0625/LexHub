"""引用核验测试：记录、去重、核验状态、渲染。

    python tests/test_citation.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harness import citation  # noqa: E402

OK, FAIL = [], []


def check(name, cond, detail=""):
    (OK if cond else FAIL).append(name)
    print(("  ✅ " if cond else "  ❌ ") + name + (f"  {detail}" if detail else ""))


def test_record_and_collect():
    print("\n[1] 记录与去重")
    citation.reset()
    citation.record([{"law": "劳动合同法", "article_no": "第八十七条", "text": "x", "source": "local"}], "search_law")
    citation.record([{"law": "劳动合同法", "article_no": "第八十七条", "text": "x", "source": "local"}], "search_law")
    citation.record([{"law": "民法典", "article_no": "第一条", "text": "y", "source": "external"}], "search_law")
    check("去重后 2 条", len(citation.raw()) == 2, str(len(citation.raw())))

    # 核验：只认 mock 的命中
    orig = citation._lookup

    def fake_lookup(law, art):
        if law == "劳动合同法":
            return {"metadata": {"law": law, "article_no": art, "law_id": "L1"}}
        return None

    citation._lookup = fake_lookup
    try:
        cites = citation.collect(verify=True)
        check("已核验标记", any(c["verified"] is True for c in cites), str(cites))
        check("未核验标记", any(c["verified"] is False for c in cites), str(cites))
        check("核验补全 law_id",
              any(c["law_id"] == "L1" for c in cites if c["law"] == "劳动合同法"))
    finally:
        citation._lookup = orig


def test_render():
    print("\n[2] 渲染到答案")
    cites = [
        {"law": "劳动合同法", "article_no": "第八十七条", "verified": True, "source": "local"},
        {"law": "民法典", "article_no": "第一条", "verified": False, "source": "external"},
    ]
    md = citation.render_markdown(cites)
    check("含标题", "参考法条" in md, md[:40])
    check("标注已核验", "已核验" in md, md[:80])
    check("标注未核验", "未核验" in md, md[:80])


def test_empty():
    print("\n[3] 空引用")
    citation.reset()
    check("空时渲染为空串", citation.render_markdown(citation.collect(verify=False)) == "")


def main():
    test_record_and_collect()
    test_render()
    test_empty()
    print(f"\n结果：通过 {len(OK)} / 失败 {len(FAIL)}")
    if FAIL:
        print("失败项:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
