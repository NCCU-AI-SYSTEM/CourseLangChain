"""課號格式(tools/course_code.py)與用到它的地方:含英文字母的課號不能被當成壞資料。

    uv run python -m tests.test_course_code

115-1 有 133 門課的 9 碼科目代號含大寫字母,例如 044M01001(東協的整合與發展)、
ZU1850001(健康經濟學)。過去幾處只收純數字,這些課在聊天候選卡片裡消失、在課表面板
貼 9 碼也補不成 13 碼。這裡的測試不需要資料庫。
"""
from __future__ import annotations

from paths import COURSE_SEMESTER, COURSE_YEAR
from tests._runner import run
from tools.course_code import is_course_id, is_subject_code, subject_code

TERM = f"{COURSE_YEAR}{COURSE_SEMESTER}"


def test_course_id_accepts_letters_in_subject_code():
    for cid in ("1151303001001", "1151044M01001", "1151ZU1850001", "1151ZS2M01001"):
        assert is_course_id(cid), cid


def test_course_id_rejects_malformed():
    for cid in ("115130300100", "11513030010011", "1151044m01001", "115A044M01001",
                "1151044M0100;", "1151044-01001", "", None):
        assert not is_course_id(cid), cid


def test_subject_code_shape():
    for code in ("303001001", "044M01001", "ZU1850001"):
        assert is_subject_code(code), code
    for code in ("30300100", "044-01001", "044m01001", ""):
        assert not is_subject_code(code), code


def test_subject_code_from_course_id():
    assert subject_code("1151044M01001") == "044M01001"
    assert subject_code(" 1151zu1850001 ") == "ZU1850001"
    assert subject_code("1151303001001") == "303001001"
    assert subject_code("not-a-course") == ""


def test_parse_formatted_docs_keeps_letter_course_ids():
    from tools.retrieve import parse_formatted_docs

    text = "\n".join([
        "1. 東協的整合與發展｜course_id: 1151044M01001｜時間: 二234｜老師: 王小明｜學分: 3",
        "2. 健康經濟學｜course_id: 1151ZU1850001｜時間: 四D56｜老師: 李大華｜學分: 3",
        "3. 統計學（一）｜course_id: 1151303001001｜時間: 三234｜老師: 張三｜學分: 3",
        "4. 壞資料｜course_id: 1151044m01001｜時間: 一12｜老師: 某｜學分: 2",
        "5. 壞資料｜course_id: 11510440100｜時間: 一12｜老師: 某｜學分: 2",
    ])
    ids = [c["course_id"] for c in parse_formatted_docs(text)]
    assert ids == ["1151044M01001", "1151ZU1850001", "1151303001001"], ids


def test_normalize_course_id_pads_letter_subject_codes():
    from tools.session_schedule import normalize_course_id

    assert normalize_course_id("044M01001", "1151") == "1151044M01001"
    assert normalize_course_id("ZU1850001", "1142") == "1142ZU1850001"
    assert normalize_course_id(" zu1850001 ") == f"{TERM}ZU1850001"
    assert normalize_course_id("303001001") == f"{TERM}303001001"
    assert normalize_course_id("1151044m01001", "1142") == "1151044M01001"


def test_normalize_course_id_leaves_other_input_alone():
    from tools.session_schedule import normalize_course_id

    assert normalize_course_id("", "1151") == ""
    assert normalize_course_id(None) == ""
    assert normalize_course_id("044-01001", "1151") == "044-01001"
    assert normalize_course_id("12345", "1151") == "12345"


def test_preference_subject_code_keeps_letters():
    from tools.preference_order import _subject_code

    assert _subject_code("1151044M01001") == "044M01001"
    assert _subject_code("1151303001001") == "303001001"
    assert _subject_code("1151044M01001") != _subject_code("1151044001001")


def test_find_course_ids_in_text():
    from tools.course_code import find_course_ids

    text = "可以選 1151044M01001、1151303001001,或暑修 1143ZU1850001。"
    assert find_course_ids(text) == ["1151044M01001", "1151303001001", "1143ZU1850001"]
    assert find_course_ids("重複 1151303001001 和 1151303001001") == ["1151303001001"]


def test_find_course_ids_skips_other_13_digit_numbers():
    from tools.course_code import find_course_ids

    # 課綱的教科書欄常帶 ISBN(審查 hv2-review-p0);日期流水號、學期碼不合理的也不算
    for text in ("ISBN 9789571234567", "ISBN 978-957-123-456-7", "單號 2026120700001",
                 "1154303001001 不是合理的學期", "0991303001001", "X1151044M01001", "1151044M010019"):
        assert find_course_ids(text) == [], text


if __name__ == "__main__":
    run(globals())
