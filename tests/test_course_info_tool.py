"""course_info_tool 的純函數測試(不需要資料庫)。

    uv run python -m tests.test_course_info_tool

這支工具讓 Brain Agent 用 course_id 直接查資料庫,所以安全邊界全在輸入檢查:
課號格式、數量上限、欄位白名單、學期。這些規則壞掉時查詢不會報錯,只會多查或查錯,
因此用測試釘住。輸出格式另外有兩個約束:
- 基本資料的五行(課程名稱、課程編號、授課老師、上課時間、學分)與回覆核對
  (harness/grounding 的 parse_detail_blocks)用同一套鍵名。
- 教師撰寫或由教師文字抽出的內容包在外部資料標記內,基本資料在標記外。
"""
from __future__ import annotations

import re

from tests._runner import run
from tools.course_info_core import (
    ALL_FIELDS,
    DEFAULT_FIELDS,
    MAX_IDS,
    SYLLABUS_MAX_IDS,
    format_info,
    parse_course_ids,
    parse_fields,
    split_term,
    truncate,
)

TERM = "1151"
ID_A = "1151234567890"
ID_B = "1151987654321"
ID_LETTER = "1151ZU1850001"
ID_OLD = "1142234567890"

_OPEN = re.compile(r"<<外部資料:\w+ 來源:")
_CLOSE = re.compile(r"<</外部資料:\w+>>")


def _course(**kw) -> dict:
    base = {
        "course_id": ID_A, "name": "機器學習", "teachers": "王小明", "time_raw": "三234",
        "credits": 3.0, "lang": "中文", "kind_label": "選修", "ge_category": None,
        "dept_name": "資訊科學系", "classroom_raw": "大仁 200", "enroll_count": 45,
        "enroll_limit": 60, "url": "https://example.edu/syllabus", "eval_reliable": 1,
        "teach_lecture": 60, "teach_discussion": 20, "teach_group": 20, "teach_elearning": 0,
        "ai_policy": None,
    }
    base.update(kw)
    return base


def _one(fields: tuple[str, ...], **extra) -> str:
    return format_info([ID_A], {ID_A: {"course": _course(), **extra}}, fields, term=TERM)


# ── 輸入檢查 ────────────────────────────────────────────────────────────────

def test_parse_course_ids_order_and_dedupe():
    ids, bad, over = parse_course_ids(f"{ID_A}, {ID_B}")
    assert ids == [ID_A, ID_B] and bad == [] and over == 0
    ids, _, _ = parse_course_ids(f"{ID_A}，{ID_B}、{ID_A}")
    assert ids == [ID_A, ID_B]


def test_parse_course_ids_rejects_garbage():
    ids, bad, _ = parse_course_ids(f"{ID_A}, 123, abc'; DROP TABLE x;--")
    assert ids == [ID_A]
    assert "123" in bad and "abc'" in bad and "DROP" in bad        # 分號也是分隔符號


def test_ids_accept_letters_in_subject_code():
    # 115-1 有 133 門課的科目代號含大寫字母(tools/course_code.py);小寫轉大寫
    ids, bad, _ = parse_course_ids(f"{ID_LETTER}, 1151044m01001")
    assert ids == [ID_LETTER, "1151044M01001"] and bad == []


def test_parse_course_ids_limit():
    many = ",".join(str(1151000000000 + i) for i in range(MAX_IDS + 5))
    ids, _, over = parse_course_ids(many)
    assert len(ids) == MAX_IDS and over == 5
    assert parse_course_ids("") == ([], [], 0)


def test_default_fields_drop_aspects():
    assert DEFAULT_FIELDS == ("basic", "grading", "teaching", "restrictions")
    assert parse_fields("")[0] == DEFAULT_FIELDS
    assert parse_fields("aspects") == (("basic", "aspects"), [])


def test_parse_fields_whitelist():
    assert parse_fields("grading, aspects") == (("basic", "grading", "aspects"), [])
    assert parse_fields("grading, password, 1=1") == (("basic", "grading"), ["password", "1=1"])


def test_syllabus_fields_in_whitelist():
    for f in ("objective", "content", "textbook", "evaluation", "note", "info"):
        assert f in ALL_FIELDS and f not in DEFAULT_FIELDS, f


def test_ids_split_on_semicolons():
    # p16 LOW-2
    ids, bad, _ = parse_course_ids(f"{ID_A};{ID_B}；{ID_LETTER}")
    assert ids == [ID_A, ID_B, ID_LETTER] and bad == []


def test_fields_ignore_case():
    # p16 LOW-4
    assert parse_fields("Grading, ASPECTS") == (("basic", "grading", "aspects"), [])


def test_split_term():
    assert split_term([ID_A, ID_OLD, ID_B], TERM) == ([ID_A, ID_B], [ID_OLD])


# ── 輸出格式 ────────────────────────────────────────────────────────────────

def test_basic_block_uses_detail_keys():
    out = _one(("basic",))
    for line in ("- 課程名稱：機器學習", f"- 課程編號：{ID_A}", "- 授課老師：王小明",
                 "- 上課時間：三234", "- 學分：3"):
        assert line in out.splitlines(), line
    assert "45/60" in out and "https://example.edu/syllabus" in out


def test_order_follows_input():
    data = {ID_B: {"course": _course(course_id=ID_B, name="資料庫系統")}, ID_A: {"course": _course()}}
    out = format_info([ID_A, ID_B], data, ("basic",), term=TERM)
    assert out.index("機器學習") < out.index("資料庫系統")


def test_cancelled():
    out = format_info([ID_A], {ID_A: {"course": _course(cancelled=1)}}, ("basic",), term=TERM)
    assert "停開" in out
    assert "停開" not in _one(("basic",))


def test_missing_current_term_id():
    out = format_info([ID_A, ID_B], {ID_A: {"course": _course()}}, ("basic",), term=TERM)
    assert ID_B in out and "找不到" in out


def test_other_term_ids_get_no_data():
    out = format_info([ID_OLD], {ID_OLD: {"course": _course(course_id=ID_OLD)}}, ("basic",), term=TERM)
    assert "非本學期" in out and "115-1" in out and ID_OLD in out
    assert "機器學習" not in out and "王小明" not in out          # 就算傳了資料也不輸出
    mixed = format_info([ID_OLD, ID_A, ID_B], {ID_A: {"course": _course()}}, ("basic",), term=TERM)
    other = next(line for line in mixed.splitlines() if "非本學期" in line)
    missing = next(line for line in mixed.splitlines() if "找不到" in line)
    assert ID_OLD in other and ID_B not in other
    assert ID_B in missing and ID_OLD not in missing


def test_grading():
    out = _one(("basic", "grading"), eval_items=[
        {"label": "期末報告", "pct": 40.0}, {"label": "期中考", "pct": 30.0}, {"label": "作業", "pct": None}])
    assert "期末報告 40%" in out and "期中考 30%" in out and "作業" in out
    out = format_info([ID_A], {ID_A: {"course": _course(eval_reliable=0), "eval_items": []}},
                      ("basic", "grading"), term=TERM)
    assert "大綱未註明" in out


def test_grading_label_kept_up_to_40_chars():
    # 驗收 b1:評分項目名稱 20 字就截斷,模型把「…」後面的內容猜錯;放寬到 40 字,超過才截
    label40 = "課堂參與與討論含每週閱讀心得" * 3  # 14 字 x 3 = 42,取前 40
    label40 = label40[:40]
    assert len(label40) == 40
    out = _one(("basic", "grading"), eval_items=[{"label": label40, "pct": 20.0}])
    assert f"{label40} 20%" in out
    out = _one(("basic", "grading"), eval_items=[{"label": label40 + "多", "pct": 20.0}])
    assert label40[:39] + "… 20%" in out and label40 + "多" not in out


def test_teaching():
    out = _one(("basic", "teaching"))
    assert "講述 60%" in out and "討論 20%" in out and "數位" not in out


def test_aspects_when_asked():
    out = _one(("basic", "aspects"), aspects={"workload": 4.0, "attendance": 2.0, "grading": 5.0})
    assert "負擔 4" in out and "歷屆評鑑" in out
    assert "出席佔分 2" in out and "大綱" in out
    assert "grading" not in out and "給分" not in out           # 沒經人工驗證的面向不輸出
    assert "沒有評鑑面向資料" in _one(("basic", "aspects"), aspects={})


def test_restrictions():
    out = _one(("basic", "restrictions"),
               restrictions=[{"type": "dept_only", "value": "資訊科學系", "polarity": "only", "hard": 1}],
               prereqs=[{"mention": "資料結構"}])
    assert "資訊科學系" in out and "先修" in out and "資料結構" in out
    assert "大綱未列" in _one(("basic", "restrictions"), restrictions=[], prereqs=[])


def test_dept_only_says_add_permit():
    # p16 MEDIUM-3、使用者決策:限本系只給警告(加簽可解),說法與 retrieve_tool 相同;限學院照舊是硬性
    out = _one(("basic", "restrictions"), prereqs=[], restrictions=[
        {"type": "dept_only", "value": "經濟學系", "polarity": "only", "hard": 1},
        {"type": "college_only", "value": "商學院", "polarity": "only", "hard": 1}])
    assert "限經濟學系（加簽可解）" in out
    assert "限商學院（硬性）" in out
    assert out.count("硬性") == 1


def test_restriction_labels_follow_access_severity():
    # p16 LOW-B:「硬性」只給修課資格不符的類別(course_search/access.py 的 exclude);
    # 不得重複修習、不計畢業學分這類是修了以後的規定,標「規定」;灌檔是警告,標「說明」
    rows = [{"type": t, "value": v, "polarity": "only", "hard": 1} for t, v in (
        ("grade_min", "大三以上"), ("status_only", "僑生"), ("no_repeat", "已修過者"),
        ("not_for_graduation", "本系生"), ("assigned", "經濟一甲"))]
    out = _one(("basic", "restrictions"), prereqs=[], restrictions=rows)
    assert "限大三以上（硬性）" in out and "限僑生（硬性）" in out
    assert "限已修過者（規定）" in out and "限本系生（規定）" in out
    assert "限經濟一甲（說明）" in out
    assert out.count("硬性") == 2


def test_basic_values_stay_on_one_line():
    # p16 LOW-C:基本資料在標記外、會被回覆核對解析,欄位值含換行時不能造出新的條列
    out = format_info([ID_A], {ID_A: {"course": _course(name="機器學習\n- 上課時間：五567", teachers="王小明\n林老師")}},
                      ("basic",), term=TERM)
    assert "- 上課時間：五567" not in out.splitlines()
    assert "- 課程名稱：機器學習 - 上課時間：五567" in out and "- 授課老師：王小明 林老師" in out


def test_weekly_truncated():
    out = _one(("basic", "weekly"), weekly=[{"topic": "x" * 500}] * 30)
    assert len(out) < 3000


def test_syllabus_truncate_matches_course_detail():
    assert truncate("字" * 800) == "字" * 800
    long = truncate("字" * 801)
    assert long == "字" * 800 + "…(已截斷)"
    assert truncate(None) == "大綱未註明" and truncate("  ") == "大綱未註明"


def test_syllabus_sections():
    syl = {"objective": "學會監督式學習", "syllabus": "迴歸、分類", "textbook": "PRML",
           "evaluation": "期中 30% 期末 40%", "note": "＠備註:無", "info": "＠異動資訊：無。"}
    out = _one(("basic", "objective", "content", "textbook", "evaluation", "note", "info"), syllabus=syl)
    for label, text in (("課程目標", "學會監督式學習"), ("教學內容", "迴歸、分類"), ("教科書", "PRML"),
                        ("評分方式(大綱原文)", "期中 30% 期末 40%")):
        assert label in out and text in out, label
    assert "＠備註" not in out and "＠異動資訊" not in out          # 只有佔位字的段落當成沒寫
    assert out.count("大綱未註明") == 2
    assert "課程目標" not in _one(("basic",), syllabus=syl)        # 沒要就不給


def test_syllabus_fields_capped():
    ids = [str(1151000000000 + i) for i in range(5)]
    data = {cid: {"course": _course(course_id=cid, name=f"課{i}"), "syllabus": {"objective": f"目標{i}"}}
            for i, cid in enumerate(ids)}
    out = format_info(ids, data, ("basic", "objective"), term=TERM)
    assert all(f"目標{i}" in out for i in range(SYLLABUS_MAX_IDS))
    assert not any(f"目標{i}" in out for i in range(SYLLABUS_MAX_IDS, 5))
    assert f"一次最多 {SYLLABUS_MAX_IDS} 門" in out


def test_free_text_inside_marker():
    out = _one(ALL_FIELDS, eval_items=[{"label": "期末報告", "pct": 40.0}],
               restrictions=[{"type": "grade_min", "value": "大三以上", "polarity": "only", "hard": 1}],
               prereqs=[], weekly=[{"topic": "導論"}], aspects={"workload": 3.0},
               syllabus={"objective": "學會監督式學習", "syllabus": "迴歸", "textbook": "PRML",
                         "evaluation": "期末 40%", "note": "需自備筆電", "info": "教室異動"})
    m_open, m_close = _OPEN.search(out), _CLOSE.search(out)
    assert m_open and m_close and m_open.start() < m_close.start()
    before, inside = out[:m_open.start()], out[m_open.end():m_close.start()]
    assert f"- 課程編號：{ID_A}" in before and "- 授課老師：王小明" in before
    for text in ("期末報告 40%", "大三以上", "導論", "學會監督式學習", "PRML", "需自備筆電", "教室異動"):
        assert text in inside and text not in before, text


def test_teachers_json_array_joined():
    # course_struct.course.teachers 是 JSON 陣列文字(真資料庫:全部都是);要寫成跟 public.course 一樣的人名
    out = format_info([ID_A], {ID_A: {"course": _course(teachers='["林基煌", "屠美亞"]')}}, ("basic",), term=TERM)
    assert "- 授課老師：林基煌、屠美亞" in out.splitlines()
    out = format_info([ID_A], {ID_A: {"course": _course(teachers="[]")}}, ("basic",), term=TERM)
    assert "- 授課老師：－" in out.splitlines()


def test_unknown_credits_line_omitted():
    # p16 LOW-3:學分不明時不寫「學分：?」,否則回覆核對會把回覆的學分「更正」成 ?
    out = format_info([ID_A], {ID_A: {"course": _course(credits=None)}}, ("basic",), term=TERM)
    assert "- 學分：" not in out and "?" not in out


def test_aspects_wrapped_with_their_own_source():
    # p16 LOW-1:面向分數來自歷屆評鑑與選課人數,不是教師寫的課綱,標記來源要分開
    out = _one(("basic", "grading", "aspects"), eval_items=[{"label": "期末報告", "pct": 40.0}],
               aspects={"workload": 3.0})
    sources = re.findall(r"<<外部資料:\w+ 來源:([^>]*)>>", out)
    assert sources == ["課綱(由授課教師撰寫)", "歷屆評鑑與選課人數整理"]
    syllabus_part = out[out.index(sources[0]):out.index(sources[1])]
    assert "期末報告" in syllabus_part and "負擔" not in syllabus_part
    assert "負擔 3" in out[out.index(sources[1]):]


def test_basic_only_has_no_marker():
    out = _one(("basic",))
    assert not _OPEN.search(out)


# ── 工具本身(不需要資料庫的路徑) ──────────────────────────────────────────

def test_names_are_rejected_with_retrieve_hint():
    from tools.course_info_tool import course_info_tool

    out = course_info_tool.invoke({"course_ids": "機器學習"})
    assert out.startswith("ERROR") and "retrieve_tool" in out and "機器學習" in out


def test_other_term_only_does_not_touch_db():
    # CI 的 DATABASE_URL 連不上:真的去連就會回「課程資料庫無法查詢」
    import paths
    from tools.course_info_tool import course_info_tool

    old = "1142" if paths.COURSE_YEAR + paths.COURSE_SEMESTER != "1142" else "1141"
    out = course_info_tool.invoke({"course_ids": f"{old}234567890"})
    assert "非本學期" in out and "無法查詢" not in out and not out.startswith("ERROR")


def test_tool_reports_ignored_fields():
    from tools.course_info_tool import course_info_tool

    out = course_info_tool.invoke({"course_ids": "1142234567890", "fields": "grading, password"})
    assert "password" in out


# ── fetch_info 用假連線(不需要資料庫) ─────────────────────────────────────

class _FakeCursor:
    """依 SQL 開頭回假資料;記下每一句 SQL 與參數。

    跟 fetch_info 用的 RealDictCursor 一樣,每一列都是 dict(欄名 -> 值),不能用位置取值。
    """

    def __init__(self, db: dict) -> None:
        self.db, self.sql, self._rows = db, [], []

    def execute(self, sql: str, params=None) -> None:
        self.sql.append((sql, params))
        if "to_regclass" in sql:
            alias = sql.rsplit(" AS ", 1)[1].strip() if " AS " in sql else "?column?"
            self._rows = [{alias: params[0] in self.db["tables"]}]
        elif "FROM course_struct.course" in sql:
            self._rows = [r for r in self.db["course"] if r["course_id"] in params[0]]
        elif "FROM public.course" in sql:
            self._rows = [r for r in self.db["syllabus"] if r["id"] in params[0]]
        else:
            table = sql.split("FROM ")[1].split()[0]
            self._rows = [r for r in self.db.get(table, []) if r["course_id"] in params[0]]

    def fetchone(self):
        return self._rows[0]

    def fetchall(self):
        return list(self._rows)


class _FakeConn:
    def __init__(self, cur: _FakeCursor) -> None:
        self.cur = cur

    def set_session(self, **kw) -> None:
        pass

    def cursor(self, cursor_factory=None):
        return self.cur

    def close(self) -> None:
        pass


def _with_fake_db(db: dict, fn):
    import psycopg2

    cur, calls = _FakeCursor(db), []
    orig = psycopg2.connect

    def connect(*a, **kw):
        calls.append(kw)
        return _FakeConn(cur)

    psycopg2.connect = connect
    try:
        return fn(), cur, calls
    finally:
        psycopg2.connect = orig


def _db(n: int = 4, tables=("course_struct.course", "course_struct.eval_item", "course_struct.aspect", "course_struct.restriction", "course_struct.weekly", "course_struct.prereq")):
    ids = [f"115100000000{i}" for i in range(n)]
    return ids, {
        "tables": set(tables),
        "course": [_course(course_id=c, name=f"課{i}") for i, c in enumerate(ids)],
        "syllabus": [{"id": c, "objective": f"目標{i}", "textbook": f"書{i}"} for i, c in enumerate(ids)],
        "course_struct.aspect": [{"course_id": c, "aspect": "workload", "value": 3.0} for c in ids],
        "course_struct.restriction": [{"course_id": ids[0], "type": "prerequisite", "value": "微積分", "polarity": "info",
                            "hard": 0}],
    }


def test_fetch_connects_with_timeouts_and_read_only():
    # p16 MEDIUM-1:statement_timeout 要連上才生效,連線本身也要有上限
    from tools.course_info_tool import fetch_info

    ids, db = _db(1)
    _, _, calls = _with_fake_db(db, lambda: fetch_info(ids, ("basic",)))
    kw = calls[0]
    assert kw.get("connect_timeout") == 3
    assert "statement_timeout=3000" in kw.get("options", "")
    assert "default_transaction_read_only=on" in kw.get("options", "")


def test_fetch_syllabus_only_first_three_and_asked_columns():
    from tools.course_info_tool import fetch_info

    ids, db = _db(4)
    order = [ids[3], ids[1], ids[0], ids[2]]
    data, cur, _ = _with_fake_db(db, lambda: fetch_info(order, ("basic", "objective", "textbook")))
    syl = [(sql, params) for sql, params in cur.sql if "public.course" in sql]
    assert len(syl) == 1
    sql, params = syl[0]
    assert params == (order[:3],)                                   # 依傳入順序的前 3 門
    assert "objective" in sql and "textbook" in sql and "syllabus," not in sql and "evaluation" not in sql
    assert "syllabus" not in data[order[3]] and data[order[0]]["syllabus"]["objective"] == "目標3"


def test_fetch_skips_missing_tables_and_splits_prereqs():
    from tools.course_info_tool import fetch_info

    ids, db = _db(2, tables=("course_struct.course", "course_struct.restriction"))
    data, cur, _ = _with_fake_db(db, lambda: fetch_info(ids, ("basic", "aspects", "restrictions")))
    assert not any("FROM course_struct.aspect" in sql for sql, _ in cur.sql)    # 舊資料包沒有 aspect 表:略過不報錯
    assert data[ids[0]]["prereqs"] == [{"mention": "微積分"}] and data[ids[0]]["restrictions"] == []


def test_tool_reports_missing_v4():
    from tools.course_info_tool import course_info_tool

    ids, db = _db(1, tables=())
    out, _, _ = _with_fake_db(db, lambda: course_info_tool.invoke({"course_ids": ids[0]}))
    assert out.startswith("ERROR") and "course_struct" in out and "ops.deploy" in out


def test_tool_does_not_leak_key_errors():
    # p16 MEDIUM-2:資料列缺欄位是程式錯誤,回一般的錯誤訊息(並記 log),不能把 'aspect' 這種字串交給模型
    from tools.course_info_tool import course_info_tool

    ids, db = _db(1)
    db["course_struct.aspect"] = [{"course_id": ids[0], "value": 3.0}]          # 少了 aspect 欄
    out, _, _ = _with_fake_db(db, lambda: course_info_tool.invoke({"course_ids": ids[0], "fields": "aspects"}))
    assert out == "ERROR: 課程資料庫無法查詢(KeyError)。"


def test_fetch_against_db():
    """有 v4 資料的資料庫才跑:確認固定 SQL 的表名、欄位名與真實 schema 對得上。"""
    try:
        import psycopg2

        import paths

        conn = psycopg2.connect(paths.DATABASE_URL, connect_timeout=3)
        try:
            cur = conn.cursor()
            cur.execute("SELECT to_regclass('course_struct.course') IS NOT NULL")
            if not cur.fetchone()[0]:
                return "資料庫沒有 course_struct schema"
            cur.execute("SELECT course_id FROM course_struct.course ORDER BY course_id LIMIT 4")
            ids = [r[0] for r in cur.fetchall()]
        finally:
            conn.close()
    except Exception as e:  # noqa: BLE001
        return f"連不上資料庫 {type(e).__name__}"
    import paths
    from tools.course_info_tool import fetch_info

    data = fetch_info(ids, ALL_FIELDS)
    assert set(data) == set(ids)
    assert all("syllabus" in data[c] for c in ids[:SYLLABUS_MAX_IDS])
    assert all("syllabus" not in data[c] for c in ids[SYLLABUS_MAX_IDS:])
    out = format_info(ids, data, ALL_FIELDS, term=paths.COURSE_YEAR + paths.COURSE_SEMESTER)
    assert all(cid in out for cid in ids)
    assert fetch_info(["1151000000000"], ("basic",)) == {}


if __name__ == "__main__":
    run(globals())
