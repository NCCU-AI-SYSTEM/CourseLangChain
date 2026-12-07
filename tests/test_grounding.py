"""P0-6:回覆的課號、時間、學分、老師要對得上工具輸出(harness/grounding)。

跑:`uv run python -m tests.test_grounding`(在 CourseLangChain/ 下)
純函數,不需要資料庫、模型、網路。

證據用最小的假 extractor 建,不依賴 tools/ 的真實格式;
各工具 extractor 自己的格式測試在 tests/test_grounding_extractors.py。
"""
from __future__ import annotations

from harness.grounding import (
    SAFE_FALLBACK_MSG,
    CourseFact,
    Evidence,
    build_evidence,
    extract_course_ids,
    extract_subject_codes,
    ground_answer,
    parse_tables,
    register_evidence_extractor,
    register_external_source,
)
from tests._runner import run

ML = CourseFact(name="機器學習", course_id="1151703001001", teacher="王小明", time="三234", credits="3")
ML_B = CourseFact(name="機器學習", course_id="1151703001002", teacher="王小明", time="五234", credits="3")
DB = CourseFact(name="資料庫系統", course_id="1151703002001", teacher="李大華", time="二56", credits="3")
ALPHA = CourseFact(name="統計學", course_id="1151044M01001", teacher="陳一", time="一34", credits="2")
TBD = CourseFact(name="專題研究", course_id="1151703009001", teacher="張三", time="未定", credits="1")


def _ev(*facts: CourseFact, extra_ids: tuple[str, ...] = (), recent: tuple[CourseFact, ...] | None = None) -> Evidence:
    ids = frozenset({f.course_id for f in facts if f.course_id} | set(extra_ids))
    return Evidence(ids=ids, facts=tuple(facts), recent=tuple(facts) if recent is None else recent)


def _table(*rows: str, header: str = "| 課程名稱 | 上課時間 | 授課老師 |") -> str:
    sep = "|" + "|".join("----------" for _ in header.strip("|").split("|")) + "|"
    return "\n".join([header, sep, *rows])


# ── claims ──────────────────────────────────────────────────────────────────

def test_extract_course_ids_numeric_and_alpha() -> None:
    text = "推薦 1151703001001 與課號1151044M01001的課,電話 0912345678901234 不算"
    assert extract_course_ids(text) == ["1151703001001", "1151044M01001"]


def test_extract_course_ids_ignores_longer_tokens() -> None:
    assert extract_course_ids("ABC1151703001001 11517030010019") == []


def test_parse_tables_finds_columns_by_header() -> None:
    text = "引言\n" + _table("| 機器學習 | 三234 | 王小明 |", header="| 課程名稱 | 上課時間 | 授課老師 | 學分 |")
    rows = parse_tables(text)
    assert len(rows) == 1
    row = rows[0]
    assert row.cells[row.columns.name] == "機器學習"
    assert row.columns.time == 1 and row.columns.teacher == 2 and row.columns.credits == 3
    assert text.splitlines()[row.line_no].startswith("| 機器學習")


def test_parse_tables_skips_tables_without_course_column() -> None:
    assert parse_tables("| 項目 | 數值 |\n|---|---|\n| 平均 | 3 |") == []


def test_parse_tables_skips_tables_without_checkable_columns() -> None:
    # Moodle 作業、志願序歷史這類表格有課名但沒有時間/老師/學分欄,不在核對範圍
    moodle = "| 課程名稱 | 作業 | 截止日期 |\n|---|---|---|\n| 1142 機器學習 | HW1 | 2026/12/10 |"
    pref = "| 學期 | 課名 | 時段 | 名額 |\n|---|---|---|---|\n| 114-1 | 個體經濟學 | 二34 | 60 |"
    assert parse_tables(moodle) == [] and all(r.columns.needs_proof for r in parse_tables(pref))
    assert ground_answer(moodle, _ev()).status == "ok" and ground_answer(pref, _ev(ML)).status == "ok"


# ── ground_answer:通過 ──────────────────────────────────────────────────────

def test_plain_reply_passes_untouched() -> None:
    r = ground_answer("你好!有什麼課程想查嗎?", _ev())
    assert r.status == "ok" and r.output == "你好!有什麼課程想查嗎?" and r.issues == ()


def test_grounded_table_passes() -> None:
    answer = _table("| 機器學習 | 三234 | 王小明 |", "| 資料庫系統 | 二56 | 李大華 |")
    r = ground_answer(answer, _ev(ML, DB))
    assert r.status == "ok" and r.output == answer


def test_time_written_differently_but_same_slots_passes() -> None:
    answer = _table("| 機器學習 | 三 234 | 王小明 |")
    assert ground_answer(answer, _ev(ML)).status == "ok"


def test_grounded_course_id_passes() -> None:
    r = ground_answer("可以考慮 1151703001001。", _ev(ML))
    assert r.status == "ok"


def test_alpha_course_id_in_evidence_passes() -> None:
    assert ground_answer("統計學 1151044M01001", _ev(ALPHA)).status == "ok"


def test_credits_numeric_equivalence() -> None:
    header = "| 課程名稱 | 上課時間 | 授課老師 | 學分 |"
    for cell in ("3", "3.0", "3 學分"):
        answer = _table(f"| 機器學習 | 三234 | 王小明 | {cell} |", header=header)
        assert ground_answer(answer, _ev(ML)).status == "ok", cell


# ── ground_answer:捏造課號 ──────────────────────────────────────────────────

def test_fabricated_course_id_replaced() -> None:
    r = ground_answer("推薦 1151999999999,很好過。", _ev(ML))
    assert r.status == "replaced"
    assert ("unknown_course_id", "1151999999999") in {(i.code, i.course) for i in r.issues}
    assert "1151999999999" not in r.output


def test_fabricated_alpha_course_id_caught() -> None:
    r = ground_answer("推薦 1151044X99001", _ev(ALPHA))
    assert r.status == "replaced"


def test_fallback_renders_recent_evidence_table() -> None:
    r = ground_answer("推薦 1151999999999", _ev(ML, DB))
    assert "以下是依課程資料庫整理的查詢結果" in r.output
    assert "| 機器學習 | 三234 | 王小明 |" in r.output
    assert "| 資料庫系統 | 二56 | 李大華 |" in r.output


def test_fallback_without_evidence_is_generic_message() -> None:
    r = ground_answer("推薦 1151999999999", _ev())
    assert r.status == "replaced" and r.output == SAFE_FALLBACK_MSG


def test_fallback_uses_recent_not_older_turns() -> None:
    ev = _ev(ML, DB, recent=(DB,))
    r = ground_answer("推薦 1151999999999", ev)
    assert "資料庫系統" in r.output and "機器學習" not in r.output


# ── ground_answer:表格屬性更正 ──────────────────────────────────────────────

def test_wrong_time_corrected_in_place() -> None:
    answer = "以下是課程:\n" + _table("| 機器學習 | 四234 | 王小明 |", "| 資料庫系統 | 二56 | 李大華 |")
    r = ground_answer(answer, _ev(ML, DB))
    assert r.status == "corrected"
    assert ("time_mismatch", "機器學習") in {(i.code, i.course) for i in r.issues}
    lines = r.output.splitlines()
    assert lines[0] == "以下是課程:"
    assert "| 機器學習 | 三234 | 王小明 |" in lines
    assert "| 資料庫系統 | 二56 | 李大華 |" in lines
    assert "四234" not in r.output


def test_wrong_credits_corrected() -> None:
    header = "| 課程名稱 | 上課時間 | 授課老師 | 學分 |"
    answer = "### 方案 1(共 6 學分,上課日:二三)\n" + _table(
        "| 機器學習 | 三234 | 王小明 | 2 |", "| 資料庫系統 | 二56 | 李大華 | 3 |", header=header)
    r = ground_answer(answer, _ev(ML, DB))
    assert r.status == "corrected"
    assert "| 機器學習 | 三234 | 王小明 | 3 |" in r.output
    assert {i.code for i in r.issues} == {"credits_mismatch"}


def test_wrong_teacher_corrected() -> None:
    r = ground_answer(_table("| 資料庫系統 | 二56 | 林老師 |"), _ev(DB))
    assert r.status == "corrected" and "| 資料庫系統 | 二56 | 李大華 |" in r.output


def test_time_fabricated_for_tbd_course_corrected() -> None:
    r = ground_answer(_table("| 專題研究 | 四78 | 張三 |"), _ev(TBD))
    assert r.status == "corrected" and "| 專題研究 | 未定 | 張三 |" in r.output


def test_unknown_evidence_time_is_not_checked() -> None:
    na = CourseFact(name="體育", course_id="1151000000001", teacher="N/A", time="N/A", credits="N/A")
    assert ground_answer(_table("| 體育 | 二A | 某老師 |"), _ev(na)).status == "ok"


# ── ground_answer:不存在的課 ────────────────────────────────────────────────

def test_unknown_course_row_dropped() -> None:
    answer = _table("| 機器學習 | 三234 | 王小明 |", "| 資料庫系統 | 二56 | 李大華 |",
                    "| 深度強化學習導論 | 四56 | 趙老師 |")
    r = ground_answer(answer, _ev(ML, DB))
    assert r.status == "corrected"
    assert "深度強化學習導論" not in r.output
    assert ("unknown_course", "深度強化學習導論") in {(i.code, i.course) for i in r.issues}
    assert r.rows_total == 3 and r.rows_dropped == 1


def test_more_than_half_rows_unknown_replaced() -> None:
    answer = _table("| 機器學習 | 三234 | 王小明 |", "| 虛構課一 | 一12 | 甲 |", "| 虛構課二 | 二12 | 乙 |")
    r = ground_answer(answer, _ev(ML))
    assert r.status == "replaced"
    assert "虛構課" not in r.output


def test_table_with_no_evidence_replaced_generic() -> None:
    r = ground_answer(_table("| 機器學習 | 三234 | 王小明 |"), _ev())
    assert r.status == "replaced" and r.output == SAFE_FALLBACK_MSG


def test_name_variant_is_not_fuzzy_matched() -> None:
    # 不做模糊比對:寫法不同就當不存在,寧可刪列也不要對錯課
    r = ground_answer(_table("| 機器學習 | 三234 | 王小明 |", "| 資料庫 | 二56 | 李大華 |",
                             "| 資料庫系統 | 二56 | 李大華 |"), _ev(ML, DB))
    assert r.status == "corrected" and r.rows_dropped == 1
    assert ("unknown_course", "資料庫") in {(i.code, i.course) for i in r.issues}


# ── 同名多班 ────────────────────────────────────────────────────────────────

def test_same_name_sections_matched_by_time() -> None:
    answer = _table("| 機器學習 | 五234 | 王小明 |")
    assert ground_answer(answer, _ev(ML, ML_B)).status == "ok"


def test_same_name_sections_ambiguous_row_dropped() -> None:
    # 兩班同名同師,寫的時間兩班都不是 → 無法判定是哪班,刪列而不是猜一班改過去
    answer = _table("| 機器學習 | 一12 | 王小明 |", "| 資料庫系統 | 二56 | 李大華 |")
    r = ground_answer(answer, _ev(ML, ML_B, DB))
    assert r.status == "corrected" and r.rows_dropped == 1
    assert "一12" not in r.output and "三234" not in r.output and "五234" not in r.output
    assert ("ambiguous_course", "機器學習") in {(i.code, i.course) for i in r.issues}


def test_name_only_fact_does_not_shadow_full_fact() -> None:
    # 志願序之類的工具只提供課名;同名的完整資料存在時,仍要用完整資料核對時間
    name_only = CourseFact(name="機器學習")
    r = ground_answer(_table("| 機器學習 | 四234 | 王小明 |"), _ev(name_only, ML))
    assert r.status == "corrected" and "| 機器學習 | 三234 | 王小明 |" in r.output


def test_name_only_fact_alone_accepts_row() -> None:
    r = ground_answer(_table("| 個體經濟學 | 二34 | 林老師 |"), _ev(CourseFact(name="個體經濟學")))
    assert r.status == "ok"


def test_same_name_resolved_by_teacher() -> None:
    other = CourseFact(name="機器學習", course_id="1151703001003", teacher="林老師", time="一12", credits="3")
    r = ground_answer(_table("| 機器學習 | 四12 | 林老師 |"), _ev(ML, other))
    assert r.status == "corrected" and "| 機器學習 | 一12 | 林老師 |" in r.output


# ── 使用者自己打的課號 ────────────────────────────────────────────────────────

def test_user_typed_course_id_allowed() -> None:
    ev = build_evidence([], [], user_input="1151703009999 這門課怎麼樣")
    assert ground_answer("1151703009999 目前查不到資料。", ev).status == "ok"


# ── course_detail 條列 ──────────────────────────────────────────────────────

def _detail(name: str, cid: str, teacher: str, time: str, credits: str) -> str:
    return (f"這門課的資訊如下:\n- 課程名稱：{name}\n- 課程編號：{cid}\n"
            f"- 授課老師：{teacher}\n- 上課時間：{time}\n- 學分：{credits}")


def test_detail_block_grounded_passes() -> None:
    assert ground_answer(_detail("機器學習", "1151703001001", "王小明", "三234", "3"), _ev(ML)).status == "ok"


def test_detail_block_wrong_time_corrected() -> None:
    r = ground_answer(_detail("機器學習", "1151703001001", "王小明", "四234", "3"), _ev(ML, ML_B))
    assert r.status == "corrected"
    assert "- 上課時間：三234" in r.output.splitlines()


def test_detail_block_unknown_course_replaced() -> None:
    r = ground_answer(_detail("虛構課", "1151703001001", "王小明", "三234", "3"), _ev(ML))
    assert r.status == "replaced"


# ── build_evidence ──────────────────────────────────────────────────────────

def _fake_extractor(text: str) -> list[CourseFact]:
    out = []
    for line in text.splitlines():
        parts = line.split(",")
        if len(parts) == 5:
            out.append(CourseFact(name=parts[0], course_id=parts[1], teacher=parts[2], time=parts[3], credits=parts[4]))
    return out


def test_build_evidence_thread_ids_and_recent_facts() -> None:
    register_evidence_extractor("fake_tool", _fake_extractor)
    older = ("fake_tool", "機器學習,1151703001001,王小明,三234,3")
    now = ("fake_tool", "資料庫系統,1151703002001,李大華,二56,3")
    other = ("unknown_tool", "提到 1151703003001")
    thread = [older, now, other]
    ev = build_evidence(thread, [now], user_input="")
    assert ev.ids == {"1151703001001", "1151703002001"}
    assert ev.echo_ids == {"1151703003001"}  # 只出現在沒有 extractor 的工具文字裡
    assert {f.name for f in ev.facts} == {"機器學習", "資料庫系統"}
    assert [f.name for f in ev.recent] == ["資料庫系統"]
    assert thread == [older, now, other]  # 不改傳入的 list


def test_build_evidence_extractor_crash_does_not_raise() -> None:
    def boom(_: str) -> list[CourseFact]:
        raise ValueError("bad format")

    register_evidence_extractor("boom_tool", boom)
    ev = build_evidence([("boom_tool", "1151703001001")], [], user_input="")
    assert ev.echo_ids == {"1151703001001"} and ev.facts == ()


def test_build_evidence_dedupes_facts() -> None:
    register_evidence_extractor("fake_tool", _fake_extractor)
    out = ("fake_tool", "機器學習,1151703001001,王小明,三234,3")
    ev = build_evidence([out, out], [out], user_input="")
    assert len(ev.facts) == 1 and len(ev.recent) == 1


# ── 當期資料庫(取代 harness-v2 的 V2 course_id_grounding)────────────────────

def test_id_in_evidence_but_not_in_term_replaced() -> None:
    # 工具的「找不到 course_id=X」訊息也會讓 X 進證據;再查一次當期資料庫才擋得住
    ev = build_evidence([("course_detail_tool", "找不到 course_id=1151999999999 的課程。")], [], user_input="")
    r = ground_answer("推薦 1151999999999", ev, existing_ids=lambda ids: set())
    assert r.status == "replaced"
    assert ("course_id_not_in_term", "1151999999999") in {(i.code, i.course) for i in r.issues}


def test_existing_ids_called_once_without_user_typed_ids() -> None:
    calls: list[list[str]] = []

    def exists(ids: list[str]) -> set[str]:
        calls.append(list(ids))
        return set(ids)

    ev = build_evidence([("x", "1151703001001")], [], user_input="1151703009999 這門呢")
    r = ground_answer("1151703001001 有,1151703009999 查不到", ev, existing_ids=exists)
    assert r.status == "ok" and calls == [["1151703001001"]]


def test_existing_ids_error_does_not_block() -> None:
    def broken(ids: list[str]) -> set[str]:
        raise RuntimeError("db down")

    r = ground_answer("推薦 1151703001001", _ev(ML), existing_ids=broken)
    assert r.status == "ok"


def test_existing_ids_not_called_without_ids() -> None:
    def never(ids: list[str]) -> set[str]:
        raise AssertionError("should not query")

    assert ground_answer(_table("| 機器學習 | 三234 | 王小明 |"), _ev(ML), existing_ids=never).status == "ok"


# ── 審查 pZ:同一門課多筆事實(HIGH check.py:96、MEDIUM check.py:82)────────────

def test_same_course_two_sources_wrong_time_corrected_not_dropped() -> None:
    # retrieve 與 course_detail 的學分寫法不同(3 / 3 學分),過去會變成兩筆、判 ambiguous 刪列
    a = CourseFact("機器學習", "1151703001001", "王小明", "三234", "3")
    b = CourseFact("機器學習", "1151703001001", "王小明", "三234", "3 學分", rank=1)
    r = ground_answer(_table("| 機器學習 | 四234 | 王小明 |"), _ev(a, b))
    assert r.status == "corrected" and "| 機器學習 | 三234 | 王小明 |" in r.output and r.rows_dropped == 0


def test_same_course_any_source_value_accepted() -> None:
    # 前提檢查只列被問的老師;retrieve 有完整的兩位。回覆寫兩位是對的,不可改成一位
    premise = CourseFact("機器學習", "1151703001001", "王小明", "三234", None, rank=9)
    full = CourseFact("機器學習", "1151703001001", "王小明、李大華", "三234", "3")
    head = "| 課號 | 課程名稱 | 上課時間 | 授課老師 |"
    r = ground_answer(_table("| 1151703001001 | 機器學習 | 三234 | 王小明、李大華 |", header=head), _ev(premise, full))
    assert r.status == "ok", r.issues
    r = ground_answer(_table("| 機器學習 | 三234 | 王小明、李大華 |"), _ev(premise, full))
    assert r.status == "ok", r.issues


def test_correction_uses_best_ranked_source() -> None:
    good = CourseFact("機器學習", "1151703001001", "王小明", "三234", "3")
    weak = CourseFact("機器學習", "1151703001001", "王小明", "四12", None, rank=9)
    r = ground_answer(_table("| 機器學習 | 五56 | 王小明 |"), _ev(weak, good))
    assert r.status == "corrected" and "| 機器學習 | 三234 | 王小明 |" in r.output


def test_teacher_title_suffix_is_not_a_mismatch() -> None:
    for cell in ("王小明老師", "王小明 教授", "王小明 等"):
        assert ground_answer(_table(f"| 機器學習 | 三234 | {cell} |"), _ev(ML)).status == "ok", cell


def test_source_without_credits_does_not_accept_wrong_credits() -> None:
    full = CourseFact("機器學習", "1151703001001", "王小明", "三234", "3")
    cand = CourseFact("機器學習", "1151703001001", "王小明", "三234", None, rank=1)
    head = "| 課程名稱 | 上課時間 | 授課老師 | 學分 |"
    r = ground_answer(_table("| 機器學習 | 三234 | 王小明 | 2 |", header=head), _ev(cand, full))
    assert r.status == "corrected" and "| 機器學習 | 三234 | 王小明 | 3 |" in r.output

# ── 審查 pZ:9 碼科目代號與小寫課號(HIGH claims.py:14)──────────────────────────

def test_extract_subject_codes() -> None:
    text = "推薦 703999001 這門課、044m99001;學號 112703001 不算;Professor 不算;1151703001001 是 13 碼"
    assert extract_subject_codes(text) == ["703999001", "044M99001"]


def test_all_digit_codes_need_course_context() -> None:
    # 純數字 9 碼要前後像課號才算(pZ 複查 LOW):學號、金額不算;含字母的照舊
    for text in ("111703001 同學你好,推薦英文(一)。", "這門課教材費約 100000000 元以下", "學號：111703001 的課表如下",
                 "電話 123456789 轉分機"):
        assert extract_subject_codes(text) == [], text
        assert ground_answer(text, _ev(ML)).status == "ok", text
    for text in ("課號 703999001", "科目代號:703999001", "微積分(703999001)", "推薦 703999001 這門課", "044M99001"):
        assert extract_subject_codes(text) != [], text


def test_fabricated_nine_char_codes_replaced() -> None:
    for code in ("703999001", "044M99001"):
        r = ground_answer(f"推薦 {code} 這門課", _ev(ML))
        assert r.status == "replaced", code
        assert ("unknown_course_id", code) in {(i.code, i.course) for i in r.issues}


def test_nine_char_code_of_evidence_course_passes() -> None:
    assert ground_answer("統計學的科目代號是 044M01001", _ev(ALPHA)).status == "ok"
    assert ground_answer("機器學習(703001001)", _ev(ML)).status == "ok"


def test_nine_char_code_typed_by_user_passes() -> None:
    ev = build_evidence([], [], user_input="703999001 這門課有開嗎")
    assert ground_answer("703999001 本學期查不到。", ev).status == "ok"


def test_lowercase_course_id_recognized() -> None:
    assert extract_course_ids("推薦 1151044m01001") == ["1151044M01001"]
    assert ground_answer("推薦 1151044m01001", _ev(ALPHA)).status == "ok"
    assert ground_answer("推薦 1151044x99001", _ev(ALPHA)).status == "replaced"


# ── 審查 pZ:哪些表格要核對(HIGH claims.py:76、MEDIUM claims.py:68、LOW claims.py:61)─

def test_transcript_and_graduation_tables_not_checked() -> None:
    # 成績單已修課、畢業學分表不是推薦,沒有時間或老師欄就不套推薦驗證
    transcript = "| 課程名稱 | 學分 | 成績 |\n|---|---|---|\n| 微積分 | 3 | A |\n| 統計學 | 3 | B |"
    grad = "| 課程 | 學分 |\n|---|---|\n| 必修 | 30 |\n| 選修 | 98 |"
    for t in (transcript, grad):
        r = ground_answer(t, _ev(ML))
        assert r.status == "ok" and r.output == t


def test_total_rows_not_checked() -> None:
    head = "| 課程名稱 | 上課時間 | 授課老師 | 學分 |"
    answer = _table("| 機器學習 | 三234 | 王小明 | 3 |", "| 合計 | | | 3 |", "| **總計** | | | 3 |", header=head)
    r = ground_answer(answer, _ev(ML))
    assert r.status == "ok" and r.output == answer


def test_decorated_headers_still_checked() -> None:
    for head in ("| **課程名稱** | **上課時間** |", "| 課程名稱(中文) | 上課時段 |", "| `課名` | 教師姓名 |"):
        r = ground_answer(f"{head}\n|---|---|\n| 假課 | 一12 |", _ev(ML))
        assert r.status == "replaced", head


def test_deadline_column_is_not_a_class_time() -> None:
    moodle = "| 課程名稱 | 作業 | 截止時間 |\n|---|---|---|\n| 1142 機器學習 | HW1 | 12/10 23:59 |"
    assert ground_answer(moodle, _ev()).status == "ok"


def test_bold_cells_and_escaped_pipe() -> None:
    assert ground_answer(_table("| **機器學習** | 三234 | **王小明** |"), _ev(ML)).status == "ok"
    lab = CourseFact("機器學習 | 實作", "1151703001009", "王小明", "三234", "3")
    rows = parse_tables(_table("| 機器學習 \\| 實作 | 三234 | 王小明 |"))
    assert len(rows) == 1 and rows[0].cells[0] == "機器學習 | 實作" and rows[0].cells[1] == "三234"
    assert ground_answer(_table("| 機器學習 \\| 實作 | 三234 | 王小明 |"), _ev(lab)).status == "ok"

# ── 審查 pZ:課號欄與課名寫法(MEDIUM check.py:79、check.py:84)──────────────────

ID_HEAD = "| 課號 | 課程名稱 | 上課時間 | 授課老師 |"


def test_detail_fake_id_bound_to_real_course_corrected() -> None:
    # 使用者打的假課號不能借真課的課名過關:課號改成事實的值
    register_evidence_extractor("fake_tool", _fake_extractor)
    ev = build_evidence([("fake_tool", "機器學習,1151703001001,王小明,三234,3")], [], user_input="1151999999999 是什麼課")
    r = ground_answer(_detail("機器學習", "1151999999999", "王小明", "三234", "3"), ev)
    assert r.status == "corrected"
    assert "- 課程編號：1151703001001" in r.output.splitlines() and "1151999999999" not in r.output
    assert ("course_id_mismatch", "機器學習") in {(i.code, i.course) for i in r.issues}


def test_id_column_unknown_id_not_bound_when_name_ambiguous() -> None:
    ev = Evidence(ids=frozenset({"1151703001001", "1151703001002", "1151703099999"}), facts=(ML, ML_B),
                  recent=(ML, ML_B), user_ids=frozenset({"1151703099999"}))
    answer = _table("| 1151703099999 | 機器學習 | 一12 | 王小明 |", "| 1151703001002 | 機器學習 | 五234 | 王小明 |",
                    "| 1151703001001 | 機器學習 | 三234 | 王小明 |", header=ID_HEAD)
    r = ground_answer(answer, ev)
    assert r.status == "corrected" and r.rows_dropped == 1 and "1151703099999" not in r.output


def test_id_matches_but_name_differs_name_corrected() -> None:
    r = ground_answer(_table("| 1151703001001 | 深度學習 | 三234 | 王小明 |", header=ID_HEAD), _ev(ML))
    assert r.status == "corrected" and "| 1151703001001 | 機器學習 | 三234 | 王小明 |" in r.output
    assert ("name_mismatch", "深度學習") in {(i.code, i.course) for i in r.issues}


def test_nine_char_id_column_matches_suffix() -> None:
    assert ground_answer(_table("| 703001001 | 機器學習 | 三234 | 王小明 |", header=ID_HEAD), _ev(ML)).status == "ok"


def test_name_with_english_suffix_or_id_corrected_to_fact_name() -> None:
    # 寬鬆比對成立時課名一併改正(pZ 複查)
    for name in ("機器學習 Machine Learning", "機器學習(1151703001001)", "機器學習（703001001）", "機器學習 (Machine Learning)"):
        r = ground_answer(_table(f"| {name} | 三234 | 王小明 |"), _ev(ML))
        assert r.status == "corrected" and "| 機器學習 | 三234 | 王小明 |" in r.output, (name, r.issues)
        assert {i.code for i in r.issues} == {"name_mismatch"}
    r = ground_answer(_table("| 虛構課(1151703001001) | 三234 | 王小明 |"), _ev(ML))
    assert r.status == "corrected" and "name_mismatch" in {i.code for i in r.issues}

# ── 審查 pZ:只出現在工具錯誤或回顯裡的課號(MEDIUM evidence.py:88、LOW evidence.py:90)─

ECHO = [("schedule_tool", "ERROR: 這些 id 都找不到:1151999999999")]


def _raise(ids: list[str]) -> set[str]:
    raise RuntimeError("db down")


def test_echo_only_id_fails_closed_when_lookup_fails() -> None:
    ev = build_evidence(ECHO, [], user_input="")
    assert "1151999999999" not in ev.ids and "1151999999999" in ev.echo_ids
    for checker in (_raise, None):
        r = ground_answer("推薦 1151999999999", ev, existing_ids=checker)
        assert r.status == "replaced", checker
        assert ("unverified_course_id", "1151999999999") in {(i.code, i.course) for i in r.issues}


def test_echo_only_id_passes_when_lookup_confirms() -> None:
    ev = build_evidence(ECHO, [], user_input="")
    assert ground_answer("推薦 1151999999999", ev, existing_ids=lambda ids: set(ids)).status == "ok"


def test_fact_backed_id_passes_when_lookup_fails() -> None:
    assert ground_answer("推薦 1151703001001", _ev(ML), existing_ids=_raise).status == "ok"


def test_user_ids_from_earlier_turns() -> None:
    ev = build_evidence([], [], user_input="1151703009999 這門呢?\n那它幾學分")
    assert ground_answer("1151703009999 本學期查不到。", ev).status == "ok"


def test_ordinal_brackets_are_not_loosened() -> None:
    # pZ probe3:英文(二) 不能對到 英文(一),否則錯的課名會配上另一門課的時間與老師
    e1 = CourseFact("英文(一)", "1151000101001", "王小明", "一34", "2")
    calc = CourseFact("微積分 I", "1151000201001", "李大華", "二34", "3")
    for row in ("| 英文(二) | 一34 | 王小明 |", "| 英文(二) | 五78 | 陳老師 |", "| 英文（下） | 一34 | 王小明 |",
                "| 微積分 II | 二34 | 李大華 |", "| 英文(B) | 一34 | 王小明 |"):
        r = ground_answer(_table(row), _ev(e1, calc))
        assert r.status == "replaced" and r.rows_dropped == 1, (row, r.issues)


# ── 審查 pZ 複查:外部 MCP 工具(Moodle)輸出裡的課號(MEDIUM PLAUSIBLE check.py:133)──

MOODLE = "課程：1142 物件導向程式設計 703009001\n作業：HW3 截止 2026-12-10\n1142703009001 物件導向程式設計"


def _term_1151(ids: list[str]) -> set[str]:
    return {i for i in ids if i.startswith("1151")}


def test_external_tool_ids_pass_without_term_check() -> None:
    register_external_source("fake_moodle_list")
    ev = build_evidence([("fake_moodle_list", MOODLE)], [], user_input="我 moodle 有什麼作業")
    for answer in ("你在物件導向程式設計(703009001)有 HW3 要交。", "你在 1142703009001 物件導向程式設計有 HW3 要交。"):
        r = ground_answer(answer, ev, existing_ids=_term_1151, current_term="1151")
        assert r.status == "ok", (answer, r.issues)


def test_external_ids_do_not_cover_other_tools_echoes() -> None:
    register_external_source("fake_moodle_list")
    ev = build_evidence([("fake_moodle_list", MOODLE), ("schedule_tool", "ERROR: 找不到:1151999999999")], [], "")
    assert "1151999999999" in ev.echo_ids and "1151999999999" not in ev.external_ids
    assert ground_answer("推薦 1151999999999", ev, existing_ids=lambda ids: set()).status == "replaced"


# ── 審查 pZ 複查:只有學分欄、或有學期欄的推薦表(LOW claims.py:126)─────────────

def test_credit_only_table_checked_when_it_lists_recommended_courses() -> None:
    answer = "| 課程名稱 | 學分 | 推薦理由 |\n|---|---|---|\n| 機器學習 | 2 | 實作多 |\n| 資料庫系統 | 3 | 好過 |\n| 假課 | 3 | 甜 |"
    r = ground_answer(answer, _ev(ML, DB))
    assert r.status == "corrected" and "| 機器學習 | 3 | 實作多 |" in r.output and "假課" not in r.output


def test_credit_only_table_of_completed_courses_still_skipped() -> None:
    # 成績單的課跟本輪查到的課同名時,不能把整張已修課表當推薦核對
    done = [CourseFact(n, rank=9) for n in ("微積分", "統計學", "機器學習")]
    answer = "| 課程名稱 | 學分 | 成績 |\n|---|---|---|\n| 微積分 | 3 | A |\n| 統計學 | 3 | B |\n| 機器學習 | 3 | A |"
    r = ground_answer(answer, _ev(ML, *done))
    assert r.status == "ok" and r.output == answer


def test_term_column_table_checked_only_for_current_term() -> None:
    head = "| 課程名稱 | 開課學期 | 上課時間 | 授課老師 |\n|---|---|---|---|\n"
    assert ground_answer(head + "| 假課 | 115-1 | 一12 | X |", _ev(ML)).status == "replaced"
    assert ground_answer(head + "| 機器學習 | 1151 | 四234 | 王小明 |", _ev(ML)).status == "corrected"
    past = "| 學期 | 課名 | 時段 | 老師 |\n|---|---|---|---|\n| 114-1 | 機器學習 | 一12 | 陳老師 |"
    assert ground_answer(past, _ev(ML)).status == "ok"


def test_external_echo_of_current_term_id_is_checked() -> None:
    # pZ 第三輪 probe4:外部工具(任何會回顯查詢詞的)回顯模型給的假課號。本學期前綴的照查,往期的才豁免
    register_external_source("fake_search_web")
    ret = "1. 機器學習｜course_id: 1151703001001｜時間: 三234｜老師: 王小明｜學分: 3"
    register_evidence_extractor("fake_ret", lambda t: [ML])
    ev = build_evidence([("fake_ret", ret), ("fake_search_web", "查無與 1151999999999 相關的公告"),
                         ("fake_search_web", "1142703009001 物件導向程式設計")], [], "")
    exists = lambda ids: {i for i in ids if i == "1151703001001"}  # noqa: E731
    r = ground_answer("推薦 1151999999999,週三上課。", ev, existing_ids=exists, current_term="1151")
    assert r.status == "replaced" and ("course_id_not_in_term", "1151999999999") in {(i.code, i.course) for i in r.issues}
    r = ground_answer("推薦 1151999999999", ev, existing_ids=_raise, current_term="1151")
    assert r.status == "replaced" and "unverified_course_id" in {i.code for i in r.issues}
    assert ground_answer("你修過 1142703009001", ev, existing_ids=exists, current_term="1151").status == "ok"

# ── 審查 pV HIGH(1):同名、同時間、同老師的多班課(B4「領導與管理專題」)────────────────

_LM_TEACHERS = "白仁德、朱琇妍、王光旭、林左裕、蕭乃沂、黃東益、陳敦源、董祥開、杜文苓"
LM = tuple(CourseFact("領導與管理專題", f"1151921041{n}", _LM_TEACHERS, "六234", "3") for n in ("001", "011", "021"))
PLAN_HEAD = "| 課程名稱 | 上課時間 | 授課老師 | 學分 |"


def _plan(lm_teacher: str, lm_time: str = "六234") -> str:
    return "### 方案 1(共 9.0 學分,上課日:一、二、六)\n" + _table(
        "| 機器學習 | 三234 | 王小明 | 3 |", "| 資料庫系統 | 二56 | 李大華 | 3 |",
        f"| 領導與管理專題 | {lm_time} | {lm_teacher} | 3 |", header=PLAN_HEAD)


def test_identical_sections_with_abbreviated_teachers_kept() -> None:
    # B4 原樣:三班的課名、時間、老師都一樣,老師縮寫成「白仁德、朱琇妍等」不能判無法辨認
    answer = _plan("白仁德、朱琇妍等")
    r = ground_answer(answer, _ev(ML, DB, *LM))
    assert r.status == "ok" and r.output == answer, r.issues


def test_identical_sections_teacher_variants_kept() -> None:
    reordered = "、".join(reversed(_LM_TEACHERS.split("、")))
    for cell in ("白仁德、朱琇妍", "朱琇妍、白仁德等", "白仁德,朱琇妍", "白仁德，朱琇妍 等", "白仁德等人",
                 "白仁德等 9 位老師", reordered, "白仁德 教授、朱琇妍 老師"):
        r = ground_answer(_plan(cell), _ev(ML, DB, *LM))
        assert r.status == "ok", (cell, r.issues)


def test_single_course_partial_teachers_not_rewritten() -> None:
    r = ground_answer(_table("| 領導與管理專題 | 六234 | 白仁德、朱琇妍等 |"), _ev(LM[0]))
    assert r.status == "ok", r.issues


def test_identical_sections_wrong_time_corrected_not_passed() -> None:
    r = ground_answer(_plan("白仁德、朱琇妍等", lm_time="五234"), _ev(ML, DB, *LM))
    assert r.status == "corrected" and r.rows_dropped == 0
    assert "| 領導與管理專題 | 六234 | 白仁德、朱琇妍等 | 3 |" in r.output and "五234" not in r.output
    assert ("time_mismatch", "領導與管理專題") in {(i.code, i.course) for i in r.issues}


def test_partial_teacher_with_stranger_still_mismatch() -> None:
    r = ground_answer(_plan("白仁德、趙假人"), _ev(ML, DB, *LM))
    assert r.status == "corrected" and "趙假人" not in r.output
    assert ("teacher_mismatch", "領導與管理專題") in {(i.code, i.course) for i in r.issues}


def test_bare_title_is_not_a_teacher_subset() -> None:
    r = ground_answer(_table("| 機器學習 | 三234 | 老師 |"), _ev(ML))
    assert r.status == "corrected" and "| 機器學習 | 三234 | 王小明 |" in r.output


_SOLO = CourseFact("機器學習", "1151703001001", "王小明", "三234", "3")
_DUO = CourseFact("機器學習", "1151703001002", "王小明、林老師", "三234", "2")


def test_partial_teacher_prefers_exact_section() -> None:
    # 兩班同時間、老師不同({王小明} 3 學分與 {王小明, 林老師} 2 學分),沒寫學分:
    # 兩班都算一致時,老師完全相同的那班優先,不是隨便挑一班
    r = ground_answer(_table("| 機器學習 | 三234 | 王小明 |"), _ev(_DUO, _SOLO))
    assert r.status == "ok", r.issues
    r = ground_answer(_table("| 機器學習 | 三234 | 王小明、林老師 | 3 |", header=PLAN_HEAD), _ev(_SOLO, _DUO))
    assert r.status == "corrected" and "| 機器學習 | 三234 | 王小明、林老師 | 2 |" in r.output


def test_all_fields_agree_beats_exact_teacher() -> None:
    # p16 LOW-3:寫「王小明、2 學分」時,{王小明, 林老師} 那班四個欄位都一致,不該先挑老師完全相同的班再改學分
    r = ground_answer(_table("| 機器學習 | 三234 | 王小明 | 2 |", header=PLAN_HEAD), _ev(_SOLO, _DUO))
    assert r.status == "ok" and r.rows_dropped == 0, r.issues


def test_exact_teacher_still_resolves_when_no_section_fully_agrees() -> None:
    # 兩班都有欄位對不上時,老師完全相同的班仍可唯一指定,照舊更正而不是刪列
    r = ground_answer(_table("| 機器學習 | 三234 | 王小明 | 4 |", header=PLAN_HEAD), _ev(_DUO, _SOLO))
    assert r.status == "corrected" and "| 機器學習 | 三234 | 王小明 | 3 |" in r.output


def test_sections_differing_in_time_still_ambiguous() -> None:
    other = CourseFact("領導與管理專題", "1151921041031", _LM_TEACHERS, "五234", "3")
    r = ground_answer(_table("| 機器學習 | 三234 | 王小明 |", "| 資料庫系統 | 二56 | 李大華 |",
                             "| 領導與管理專題 | 一12 | 白仁德等 |"), _ev(ML, DB, LM[0], other))
    assert r.rows_dropped == 1 and ("ambiguous_course", "領導與管理專題") in {(i.code, i.course) for i in r.issues}


def test_unknown_id_not_bound_to_identical_section() -> None:
    # 假課號(使用者打過的)配上多班課的課名,不能挑一班把課號改過去
    ev = Evidence(ids=frozenset({f.course_id for f in LM} | {"1151921041999"}), facts=LM, recent=LM,
                  user_ids=frozenset({"1151921041999"}))
    answer = _table("| 1151921041999 | 領導與管理專題 | 六234 | 白仁德等 |",
                    *(f"| {f.course_id} | 領導與管理專題 | 六234 | 白仁德等 |" for f in LM[:2]), header=ID_HEAD)
    r = ground_answer(answer, ev)
    assert r.rows_dropped == 1 and "1151921041999" not in r.output
    assert r.output.count("1151921041001") == 1


def test_dropped_row_under_plan_summary_replaces_answer() -> None:
    # 刪列後標題的總學分、上課日會跟表格矛盾 → 整段換掉,不留前後矛盾的答案
    answer = "### 方案 1(共 9 學分,上課日:二、三、四)\n" + _table(
        "| 機器學習 | 三234 | 王小明 | 3 |", "| 資料庫系統 | 二56 | 李大華 | 3 |",
        "| 深度強化學習導論 | 四56 | 趙老師 | 3 |", header=PLAN_HEAD)
    r = ground_answer(answer, _ev(ML, DB))
    assert r.status == "replaced" and "共 9 學分" not in r.output and "深度強化學習導論" not in r.output


def test_dropped_row_with_prose_total_replaces_answer() -> None:
    answer = _table("| 機器學習 | 三234 | 王小明 |", "| 資料庫系統 | 二56 | 李大華 |",
                    "| 深度強化學習導論 | 四56 | 趙老師 |") + "\n\n以上三門課總學分為 9 學分。"
    assert ground_answer(answer, _ev(ML, DB)).status == "replaced"


# p16 MEDIUM-1:刪列後要不要整段換掉,看表格以外有沒有對整張表的彙總。四門課刪一門(不到一半)。
_FOUR = ("| 機器學習 | 三234 | 王小明 | 3 |", "| 資料庫系統 | 二56 | 李大華 | 3 |", "| 統計學 | 一34 | 陳一 | 2 |",
         "| 深度強化學習導論 | 四56 | 趙老師 | 3 |")


def _drop_one(before: str = "", after: str = "", header: str = PLAN_HEAD, rows: tuple[str, ...] = _FOUR) -> str:
    r = ground_answer(before + _table(*rows, header=header) + after, _ev(ML, DB, ALPHA))
    assert r.rows_dropped == 1 and "深度強化學習導論" not in r.output, r
    return r.status


def test_summary_scheduler_heading_replaces() -> None:
    assert _drop_one("### 方案 1(共 11 學分,上課日:一、二、三、四)\n") == "replaced"


def test_summary_prose_total_replaces() -> None:
    assert _drop_one(after="\n\n總學分為 11 學分。") == "replaced"


def test_summary_yigong_replaces() -> None:
    assert _drop_one(after="\n\n這四門課一共 11 學分。") == "replaced"


def test_summary_number_after_heji_replaces() -> None:
    assert _drop_one(after="\n\n學分合計:11") == "replaced"


def test_summary_number_after_total_credits_replaces() -> None:
    assert _drop_one(after="\n\n總學分:11") == "replaced"


def test_summary_rewritten_plan_heading_replaces() -> None:
    assert _drop_one("### 方案 A(11 學分,含週四)\n") == "replaced"


def test_summary_bold_plan_heading_replaces() -> None:
    assert _drop_one("**方案 2**:共 9 學分\n") == "replaced"


def test_summary_days_per_week_replaces() -> None:
    assert _drop_one(after="\n\n每週要上課四天。") == "replaced"


def test_single_course_credits_in_prose_keeps_correction() -> None:
    assert _drop_one(after="\n\n機器學習共 3 學分,是必修。") == "corrected"


def test_mentioning_class_days_keeps_correction() -> None:
    assert _drop_one(after="\n\n建議確認每門課的上課日。") == "corrected"


def test_class_day_column_header_keeps_correction() -> None:
    rows = tuple(r.replace("三234", "三").replace("二56", "二").replace("一34", "一").replace("四56", "四") for r in _FOUR)
    assert _drop_one(header="| 課程名稱 | 上課日 | 授課老師 | 學分 |", rows=rows) == "corrected"


def test_other_table_total_keeps_correction() -> None:
    other = "\n\n你已修課程:\n| 學期 | 已修學分 |\n|---|---|\n| 114-1 | 共 18 學分 |"
    assert _drop_one(after=other) == "corrected"


def test_no_summary_keeps_correction() -> None:
    assert _drop_one("### 推薦課程\n") == "corrected"


if __name__ == "__main__":
    run(globals())
