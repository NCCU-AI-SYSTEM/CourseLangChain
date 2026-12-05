"""course_search.slots: rule extraction of weekday, time, language, credits, kind and GE category.

    uv run python -m tests.test_cs_slots

From scheduling_test v5.0（2dd2834）.
"""
from tests._runner import raises, run

from course_search.condition_result import ConditionResult
from course_search.slots import clean_units, extract, merge_conditions

# R-set gold plans (data/v4/rset/r_gold.jsonl), closed dimensions only. Two gold rows encode the
# same situation differently (r116 只有週二跟週四有空, r120 週一到週三下午都滿了); they are left for
# the second annotator (ROADMAP T3) instead of being fitted here.
GOLD = [
    ("週三下午有什麼通識可以修", {"weekday": [3], "hour_range": [13, 18], "kind": ["通識"]}, {}),
    ("不要早八，有沒有下午的體育課", {"kind": ["體育"], "hour_range": [13, 18]}, {"hour_range": [8, 9]}),
    ("我週五想放假，有哪些選修不在週五", {"kind": ["選修"]}, {"weekday": [5]}),
    ("一 D56 這個時段有沒有外院可以修的課", {"weekday": [1], "hour_range": [13, 16]}, {}),
    ("晚上 EFG 有開什麼有趣的課", {"hour_range": [18, 21]}, {}),
    ("二 34 跟四 34 都空著，可以填什麼", {"weekday": [2, 4], "hour_range": [10, 12]}, {}),
    ("中午 56 有沒有不錯的通識", {"kind": ["通識"], "hour_range": [14, 16]}, {}),
    ("早上 12 節的課有比較不擠的嗎", {"hour_range": [8, 10]}, {}),
    ("我還差 4 學分社會通識，有推薦的嗎", {"lmt_kind": ["社會通識"]}, {}),
    ("大四最後一學期還差 3 學分自然通識，選什麼最保險", {"lmt_kind": ["自然通識"]}, {}),   # 還差 N 學分 is no point condition (2026/11/29)
    ("中文通識還差 2 學分，有沒有寫作負擔小的", {"lmt_kind": ["中文通識"]}, {}),
    ("非本院可以選 EMI 的政治學概論嗎", {"course_lang": ["英文"]}, {}),
    ("不想修英文授課的，有中文班的國際金融嗎", {"course_lang": ["中文"]}, {}),
    ("想練英文口說，有沒有討論很多的全英課", {"course_lang": ["英文"]}, {}),
    ("想找週二或週四下午、外院能修、跟行銷有關的 3 學分課", {"weekday": [2, 4], "hour_range": [13, 18], "point": 3}, {}),
    ("有沒有甜涼又不用分組、而且不是早八的社會通識", {"lmt_kind": ["社會通識"]}, {"hour_range": [8, 9]}),
    ("不要週一、不要分組、不要期末考，有什麼通識", {"kind": ["通識"]}, {"weekday": [1]}),
    ("週五沒課、loading 輕、自然通識 2 學分", {"lmt_kind": ["自然通識"], "point": 2, "weekday": [5]}, {}),   # free day (T3, 2026/11/29)
    ("不想再修英文授課了，有沒有中文的經濟相關選修，週四以外", {"course_lang": ["中文"], "kind": ["選修"]}, {"weekday": [4]}),
    ("我還差人文通識 2 學分，想要甜、不點名、晚上的", {"lmt_kind": ["人文通識"], "hour_range": [18, 24]}, {}),
    ("早上不要有課、週五不要有課，還要湊到 18 學分", {}, {"hour_range": [8, 12], "weekday": [5]}),
    ("早八 不要 體育", {"kind": ["體育"]}, {"hour_range": [8, 9]}),
]


def canon(d: dict) -> dict:
    """Gold sometimes adds kind 通識 next to a 通識 category; both filter the same courses."""
    out = {k: (float(v) if k == "point" else v) for k, v in d.items()}
    if "lmt_kind" in out and out.get("kind") == ["通識"]:
        out.pop("kind")
    return out


def test_extract_matches_gold():
    for query, must, must_not in GOLD:
        got = extract(query)
        assert canon(got.must) == canon(must) and canon(got.must_not) == canon(must_not)


def test_no_false_conditions():
    for query in ["想學英文", "有推薦的英文課嗎", "這學期必修很重，想找一門輕鬆的課",
                                   "大四有優先嗎", "還要湊到 13 學分", "不想要每週交心得的課"]:
        got = extract(query)
        assert not got.must and not got.must_not


def test_day_range_expands():
    assert extract("週一到週三晚上").must == {"weekday": [1, 2, 3], "hour_range": [18, 24]}


# T1 sentences (gpt-oss phrasing) that broke the clause-wide negation of the first version
def test_negation_binds_to_the_adjacent_mention():
    for query, must, must_not in [
    ("週二下午有2學分程式設計或網頁製作入門課嗎不要早八", {"weekday": [2], "hour_range": [13, 18], "point": 2.0},
     {"hour_range": [8, 9]}),
    ("星期四早上不要早八的3 學分數據分析課", {"weekday": [4], "hour_range": [8, 12], "point": 3.0}, {"hour_range": [8, 9]}),
    ("禮拜四性別議題3學分早上不要早八嗎", {"weekday": [4], "hour_range": [8, 12], "point": 3.0}, {"hour_range": [8, 9]}),
    ("有程式設計網頁入門不早八的課推薦嗎", {}, {"hour_range": [8, 9]}),
    ("想找民法入門的課哪天不排在週五", {}, {"weekday": [5]}),
    ("想找實務技能、職涯準備的課請別排早八", {}, {"hour_range": [8, 9]}),
    ("想找星期二不上課的通識 有推薦嗎", {"kind": ["通識"]}, {"weekday": [2]}),
    ("想找日文課週三別上課", {}, {"weekday": [3]}),
]:
        got = extract(query)
        assert got.must == must and got.must_not == must_not


def test_credit_after_weekday_is_not_a_period():
    assert extract("週五 2 學分的課").must == {"weekday": [5], "point": 2.0}


def test_merge_policies():
    llm = ConditionResult(must={"unit": ["資科"], "course_lang": ["英文"]})
    rules = ConditionResult(must={"weekday": [3]})
    assert merge_conditions(llm, rules, "rules").must == {"unit": ["資科"], "weekday": [3]}
    assert merge_conditions(llm, rules, "fill").must == {"unit": ["資科"], "course_lang": ["英文"], "weekday": [3]}


UNITS = {"法律碩一法律博一", "會計三", "中文一", "資科三四", "數學二"}


def test_clean_units():
    for query, values, kept in [
    ("外院大二，想修法律系的課但不要太硬、不要早八", ["法律"], ["法律"]),       # r220: gold keeps 法律
    ("非法律系想懂一點民法，有沒有適合的入門課", ["非法律系"], []),
    ("中文系以外的人可以修的文學課有推薦嗎", ["中文系"], []),
    ("推薦數學系以外也能修的數學課", ["數學系以外"], []),
    ("外系能修的新聞寫作課有哪些", ["外系"], []),
    ("晚上 EFG 有開什麼有趣的課", ["EFG"], []),
    ("資料庫管理一階排 1 不一定上？那是看什麼", ["資科"], []),
    ("想往行銷業走，商院外的人要修什麼", ["商院外"], []),
    ("財政系有講ESG永續氣候變遷的課嗎", ["財政"], []),              # 財政 is not in UNITS below
    ("有沒有會計系開的 AI 課", ["會計"], ["會計"]),
    ("想修政治學基礎星期四沒課的有嗎", ["政治"], []),
    ("想找法律相關課程不要星期五", ["法律"], []),
    ("找台灣史 3 學分 社會通識 誰有推薦", ["社會"], []),
    ("有沒有心理學相關的英文授課課程", ["心理"], []),
]:
        assert clean_units(values, query, UNITS) == kept


def test_merge_keeps_open_kinds():
    llm = ConditionResult(must={"kind": ["必修", "通識"]})
    rules = ConditionResult(must={"kind": ["體育"]})
    assert merge_conditions(llm, rules, "rules").must == {"kind": ["必修", "體育"]}
    assert merge_conditions(llm, rules, "fill").must == {"kind": ["體育"]}
    with raises(ValueError):
        merge_conditions(llm, rules, "both")


if __name__ == "__main__":
    run(globals())
