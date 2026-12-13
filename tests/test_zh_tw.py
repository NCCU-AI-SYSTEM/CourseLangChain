"""Simplified-to-traditional filter on the final answer (harness/zh_tw.py, main._finalize_answer).

    uv run python -m tests.test_zh_tw

The names test reads course names, teacher names and units from a crawler SQLite file (the COURSE and
TEACHER tables); set ZHTW_NAMES_DB to its path. Without it that test is skipped. The other tests need
no database, model or network.
"""
from __future__ import annotations

import os
import random
import sqlite3
from pathlib import Path

from harness.zh_tw import _TABLE, _TABLE_PATH, table_size, to_traditional
from tests._runner import run

# 繁體本來就合法(或是台灣人名常用的異體)的字,表裡不能有
LEGIT = "台里后发面只干云群峰床秘恒温荣咏瑶数咤"
SAMPLE = "请问这门课的老师们什么时候来？学生个人当然可以问。"


def test_converts_simplified_only_chars() -> None:
    out, n = to_traditional("请问这门课")
    assert (out, n) == ("請問這門課", 5), (out, n)
    out, n = to_traditional(SAMPLE)
    assert out == "請問這門課的老師們什麼時候來？學生個人當然可以問。", out
    assert n == sum(1 for a, b in zip(SAMPLE, out) if a != b)


def test_common_simplified_words() -> None:
    assert to_traditional("什么")[0] == "什麼"
    assert to_traditional("一万个")[0] == "一萬個"
    assert to_traditional("为什么")[0] == "為什麼"
    assert to_traditional("机器学习与网络体育")[0] == "機器學習與網絡體育"


def test_traditional_text_is_untouched() -> None:
    for text in ("", "個體經濟學", "資料庫系統 1151703001001 | 三234 | A+", "台灣大學 里長 皇后 頭髮 麵包 只有 乾燥 發展 幹部"):
        assert to_traditional(text) == (text, 0), text
    for ch in LEGIT:
        assert to_traditional(ch) == (ch, 0), ch
    assert to_traditional("english 123 ，。「」\n") == ("english 123 ，。「」\n", 0)


def test_no_word_level_conversion() -> None:
    # s2twp 會把「软件」改成「軟體」、「信息」改成「資訊」;這裡只換字
    assert to_traditional("软件 信息")[0] == "軟件 信息"


def test_table_is_sane() -> None:
    assert table_size() > 2500, table_size()
    for simplified, traditional in _TABLE.items():
        s = chr(simplified)
        assert s != traditional and len(traditional) == 1, (s, traditional)
        assert ord(traditional) not in _TABLE, f"{s}->{traditional} chains"
    assert _TABLE_PATH.exists()
    # 一簡對多繁、字義要看詞的字不轉
    assert to_traditional("发复尽并")[1] == 0
    # OpenCC 的 s2t 目標是香港/舊字形;表裡的目標必須是台灣字形
    assert not set("爲衆麪啓僞") & set(_TABLE.values())


def test_idempotent() -> None:
    once = to_traditional(SAMPLE)[0]
    assert to_traditional(once) == (once, 0)


def test_any_split_gives_same_result() -> None:
    """Streaming applies the function to each chunk: every way of cutting a text must agree."""
    rng = random.Random(7)
    pool = list(SAMPLE + LEGIT + "個體經濟學ABC 123\n|") + ["​", "𠀀", "😀"]
    for _ in range(300):
        text = "".join(rng.choice(pool) for _ in range(rng.randint(0, 80)))
        whole, n = to_traditional(text)
        cuts = sorted(rng.sample(range(len(text) + 1), k=min(len(text) + 1, rng.randint(1, 6))))
        parts = [text[a:b] for a, b in zip([0, *cuts], [*cuts, len(text)])]
        results = [to_traditional(p) for p in parts]
        assert "".join(r[0] for r in results) == whole
        assert sum(r[1] for r in results) == n


def test_finalize_answer_converts_before_grounding_and_logs_count_only() -> None:
    import logging

    for key, value in {"OPENAI_API_KEY": "x", "OPENAI_MODEL": "m", "MOODLE_MCP_URL": ""}.items():
        os.environ.setdefault(key, value)   # main builds the agent at import time; nothing is sent
    import main

    records: list[logging.LogRecord] = []

    class _Keep(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _Keep()
    main.logger.addHandler(handler)
    old_level = main.logger.level
    main.logger.setLevel(logging.INFO)
    try:
        text, event = main._finalize_answer("请问这门课的老师是谁？", [], [], "个经的老师是谁")
    finally:
        main.logger.removeHandler(handler)
        main.logger.setLevel(old_level)
    assert text == "請問這門課的老師是誰？", text
    assert event is None, event
    logged = [r for r in records if "zh_tw" in r.getMessage()]
    assert len(logged) == 1 and logged[0].getMessage() == "answer zh_tw filter: converted=7", [r.getMessage() for r in records]
    assert not any("请" in r.getMessage() or "請" in r.getMessage() for r in records)
    # 沒有簡體字時不記
    records.clear()
    main.logger.addHandler(handler)
    main.logger.setLevel(logging.INFO)
    try:
        main._finalize_answer("個體經濟學", [], [], "個經")
    finally:
        main.logger.removeHandler(handler)
        main.logger.setLevel(old_level)
    assert not [r for r in records if "zh_tw" in r.getMessage()]


def _release_texts(db_path: Path) -> list[str]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        queries = [
            "select name from COURSE", "select nameEn from COURSE", "select teacher from COURSE",
            "select unit from COURSE", "select dp1 from COURSE", "select dp2 from COURSE",
            "select dp3 from COURSE", "select id from COURSE", "select name from TEACHER",
        ]
        texts: set[str] = set()
        for q in queries:
            texts.update(r[0] for r in con.execute(q) if isinstance(r[0], str))
        # 老師欄是「、」串起來的;單獨的姓名也查
        for t in list(texts):
            texts.update(p for p in t.split("、") if p)
        return sorted(texts)
    finally:
        con.close()


def test_release_names_unchanged() -> str | None:
    path = os.environ.get("ZHTW_NAMES_DB")
    if not path or not Path(path).exists():
        return "set ZHTW_NAMES_DB to a crawler SQLite file to run"
    texts = _release_texts(Path(path))
    assert len(texts) > 1000, len(texts)
    changed = [t for t in texts if to_traditional(t)[0] != t]
    assert not changed, f"{len(changed)} of {len(texts)} changed, first: {changed[:5]}"
    print(f"  {len(texts)} distinct course/teacher/unit strings unchanged")
    return None


if __name__ == "__main__":
    run(globals())
