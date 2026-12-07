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


def flat(d: dict) -> dict:
    """A bound slot projected back onto weekday + hour_range, and kind_ge back into kind. The gold and
    the clock-time tests below predate both; they are pinned in tests/test_cs_bound_slot.py and
    tests/test_cs_p0_followups.py."""
    out = {k: v for k, v in d.items() if k not in ("slot", "kind_ge")}
    if "kind_ge" in d:   # 通識 as its own dimension (P0 follow-up (3)); the gold keeps it in kind, first
        out["kind"] = d["kind_ge"] + d.get("kind", [])
    for x in d.get("slot", []):
        out["weekday"] = sorted(set(out.get("weekday", [])) | set(x["weekday"]))
        lo, hi = x["hour_range"]
        out["hour_range"] = [min(out["hour_range"][0], lo), max(out["hour_range"][1], hi)] \
            if "hour_range" in out else [lo, hi]
    return out


def fx(q: str) -> tuple[dict, dict]:
    c = extract(q)
    return flat(c.must), flat(c.must_not)


def canon(d: dict) -> dict:
    """Gold sometimes adds kind 通識 next to a 通識 category; both filter the same courses."""
    out = {k: (float(v) if k == "point" else v) for k, v in flat(d).items()}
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
    assert fx("週一到週三晚上")[0] == {"weekday": [1, 2, 3], "hour_range": [18, 24]}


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
        assert fx(query) == (must, must_not), (query, fx(query))


def test_credit_after_weekday_is_not_a_period():
    assert extract("週五 2 學分的課").must == {"weekday": [5], "point": 2.0}


def test_merge_policies():
    llm = ConditionResult(must={"unit": ["資科"], "course_lang": ["英文"]})
    rules = ConditionResult(must={"weekday": [3]})
    assert merge_conditions(llm, rules, "rules").must == {"unit": ["資科"], "weekday": [3]}
    assert merge_conditions(llm, rules, "fill").must == {"unit": ["資科"], "course_lang": ["英文"], "weekday": [3]}
    # a bound slot from the rules replaces the planner's loose time of day under fill too
    slot = [{"weekday": [5], "hour_range": [13, 18], "fit": "overlap"}]
    merged = merge_conditions(ConditionResult(must={"hour_range": [8, 12]}),
                              ConditionResult(must={"weekday": [5], "slot": slot}), "fill")
    assert merged.must == {"weekday": [5], "slot": slot}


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


# ── clock times (lead p8, 2026/12/07) ───────────────────────────────────────
# 星期一早上8點 was read as period 8 (17-18): the digit after 早上 went to the period-code pattern.
# A number followed by 點 / 時 is a clock hour; periods keep their codes (第8節, 8節, 早上 12 節, 中午 56).
# NCCU periods (course_search.time_parser): 1-4 = 08-12, C = 12-13, D = 13-14, 5-8 = 14-18, E-H = 18-22.
# Without 早上 / 下午 / 晚上: 1-6 can only be afternoon or evening (no class starts at 1-6 a.m.), 7-12 is
# read as written (morning, noon), 13-23 is a 24-hour clock.
CLOCK = [
    ("早上8點", [8, 9]),
    ("上午10點", [10, 11]),
    ("早上十點", [10, 11]),
    ("中午12點", [12, 13]),
    ("中午1點", [13, 14]),
    ("下午3點", [15, 16]),
    ("下午3點半", [15, 16]),
    ("下午三點", [15, 16]),
    ("晚上7點", [19, 20]),
    ("傍晚6點", [18, 19]),
    ("8點", [8, 9]),
    ("3點", [15, 16]),
    ("15點", [15, 16]),
    ("8點到10點", [8, 10]),
    ("早上9點到11點半", [9, 12]),
    ("下午2點到4點", [14, 16]),
    ("下午2點~4點", [14, 16]),
    ("10點到2點", [10, 14]),
]


def test_clock_hours():
    for q, want in CLOCK:
        assert extract(q).must.get("hour_range") == want, (q, extract(q).must)


def test_periods_keep_their_meaning():
    for q, want in [("第8節", [17, 18]), ("8節", [17, 18]), ("早上 12 節的課", [8, 10]), ("中午 56", [14, 16]),
                    ("下午 56 的課", [14, 16]), ("一 D56", [13, 16]), ("早八", [8, 9])]:
        assert fx(q)[0].get("hour_range") == want, (q, fx(q))


def test_weekday_then_clock_is_not_a_period():
    assert fx("星期一8點的課")[0] == {"weekday": [1], "hour_range": [8, 9]}


def test_the_over_constrained_question():
    """Production, 2026/12/07: the reply listed Monday periods 7-8."""
    assert fx("星期一早上8點、2學分、不要期中考的統計課") == ({"weekday": [1], "hour_range": [8, 9], "point": 2.0}, {})


def test_negated_clock_time():
    c = extract("不要早上8點的課")
    assert c.must_not == {"hour_range": [8, 9]} and "hour_range" not in c.must


def test_credits_and_counts_are_not_clock_times():
    assert "hour_range" not in extract("3 學分的課").must
    assert "hour_range" not in extract("有沒有8點檔的影視課").must
    assert "hour_range" not in extract("期末報告佔100點的課").must


def test_a_bit_is_not_one_oclock():
    """輕鬆一點 means a bit easier: a bare 一點 is never a clock hour. Other Chinese numerals follow the
    rule for digits (p16 LOW-4): 三點的課 is 15-16."""
    for q in ("想找輕鬆一點的通識", "作業少一點的課", "早一點下課", "星期一點名嚴格嗎", "多一點點實作"):
        assert "hour_range" not in extract(q).must, q
    assert extract("簡單一點、下午的課").must.get("hour_range") == [13, 18]
    assert extract("三點的課").must.get("hour_range") == [15, 16]
    assert extract("十點").must.get("hour_range") == [10, 11]
    assert extract("下午兩點到四點").must.get("hour_range") == [14, 16]


def test_range_with_the_unit_only_at_the_end():
    """p16 HIGH-1: 下午3到5點 was 下午 period 3 plus 17-18, unioned into [10, 18]; 3-5點 became 17-18."""
    for q, want in [("下午3到5點", [15, 17]), ("3-5點", [15, 17]), ("3~5點", [15, 17]),
                    ("8到10點", [8, 10]), ("晚上7到9點", [19, 21])]:
        assert extract(q).must.get("hour_range") == want, (q, extract(q).must)
    assert fx("週二下午2到4點")[0] == {"weekday": [2], "hour_range": [14, 16]}


def test_before_and_after():
    """p16 MEDIUM-1: 以後 / 之後 / 後 run to the last period (22), 以前 / 之前 / 前 from the first (6)."""
    for q, want in [("下午3點以後", [15, 22]), ("下午3點之後的課", [15, 22]), ("晚上7點後", [19, 22]),
                    ("早上10點前", [6, 10]), ("早上10點以前", [6, 10]), ("下午2點之前", [6, 14])]:
        assert extract(q).must.get("hour_range") == want, (q, extract(q).must)


def test_weekday_with_a_time_and_no_class_is_free_time():
    """週五下午3點以後沒課: free then, find Friday courses inside 15-22 (user, 2026/12/07). Was must
    Friday, must_not 15-22 on every day until fix/weekday-bound-slot."""
    c = extract("週五下午3點以後沒課")
    assert c.must == {"weekday": [5], "slot": [{"weekday": [5], "hour_range": [15, 22], "fit": "within"}]}
    assert c.must_not == {}


def test_points_and_counts_are_not_clock_times():
    """p16 LOW-1."""
    for q in ("第1點要星期一", "差1點", "還差2點學分", "3時數", "差兩點"):
        assert "hour_range" not in extract(q).must and "hour_range" not in extract(q).must_not, q


def test_colon_times():
    """p16 LOW-2."""
    for q, want in [("週一 8:00", [8, 9]), ("早上8:10", [8, 9]), ("8:30", [8, 9]), ("下午1:30到3:20", [13, 16]),
                    ("14:00", [14, 15])]:
        assert fx(q)[0].get("hour_range") == want, (q, fx(q))
    assert extract("週一 8:00").must.get("weekday") == [1]


def test_a_time_outside_class_hours_adds_no_condition():
    """No class runs before 06 or from 22 (time_parser: A starts 06, H ends 22). Such a time, with its
    早上 / 晚上, adds no time condition (p16 round 2 HIGH-A): falling back to the whole evening turned
    晚上10點以後不要排課 into "evening only" and 不要晚上11點的課 into "no evening at all"."""
    for q in ("晚上11點的課", "晚上10點到12點", "早上5點", "晚上10點以後的課",
              "晚上10點以後不要排課", "晚上11點以後沒課", "不要晚上11點的課", "早上6點以前不要排課"):
        c = extract(q)
        assert "hour_range" not in c.must and "hour_range" not in c.must_not, (q, c.must, c.must_not)
    c = extract("週四晚上11點以後沒課")
    assert c.must == {"weekday": [4]} and c.must_not == {}


def test_front_and_back_are_not_before_and_after():
    """p16 round 2 MEDIUM-A: 前面 / 後面 / 後來 / 後悔 are not 以前 / 以後."""
    for q, want in [("3點前面那門", [15, 16]), ("下午3點後面那堂", [15, 16]), ("8點後面", [8, 9])]:
        assert extract(q).must.get("hour_range") == want, (q, extract(q).must)
    assert extract("5點後來改了").must.get("hour_range") == [17, 18]    # the hour itself (p16 round 3 LOW-B)
    assert extract("下午3點後").must.get("hour_range") == [15, 22]       # 後 alone still means after
    assert extract("早上10點前").must.get("hour_range") == [6, 10]


def test_around_is_not_before():
    """p16 round 3 LOW-C: 3點前後 is about 3 o'clock, not before it."""
    for q in ("3點前後", "下午3點前後的課"):
        assert extract(q).must.get("hour_range") == [15, 16], (q, extract(q).must)


def test_a_range_ending_at_or_after_22_is_cut_at_22():
    """p16 round 3 HIGH-B: period H ends at 22, the usual end of an evening range. Only the start
    must fall in class hours; the end is cut to 22, and a negated range still excludes."""
    for q, must, must_not in [
        ("晚上7點到10點的課", {"hour_range": [19, 22]}, {}),
        ("不要晚上7點到10點", {}, {"hour_range": [19, 22]}),
        ("晚上6點到10點不要排課", {}, {"hour_range": [18, 22]}),
        ("不要晚上9點到11點", {}, {"hour_range": [21, 22]}),
        ("下午3點到晚上10點", {"hour_range": [15, 22]}, {}),
        ("18點到22點", {"hour_range": [18, 22]}, {}),
        ("晚上9點半到10點", {"hour_range": [21, 22]}, {}),
    ]:
        c = extract(q)
        assert (c.must, c.must_not) == (must, must_not), (q, c.must, c.must_not)
    assert extract("11點到11點半").must.get("hour_range") == [11, 12]   # same hour, not 11 to 23:30
    for q in ("晚上10點到12點", "早上5點到9點不要"):   # a start outside class hours still adds nothing
        c = extract(q)
        assert "hour_range" not in c.must and "hour_range" not in c.must_not, (q, c.must, c.must_not)


def test_one_oclock_in_a_range():
    """p16 round 2 LOW-A: in a range 一點 is a time, not "a bit"."""
    assert extract("一點到三點").must.get("hour_range") == [13, 15]
    assert "hour_range" not in extract("輕鬆一點").must


def test_bare_seven_is_read_as_written():
    """p16 LOW-3: kept as 07 (period B), see slots._clock."""
    assert extract("7點的課").must.get("hour_range") == [7, 8]


# Regression set (lead p8, 2026/12/07): questions with clock times, as students type them.
CLOCK_QUESTIONS = [
    ("星期一早上8點、2學分、不要期中考的統計課", {"weekday": [1], "hour_range": [8, 9], "point": 2.0}, {}),
    ("週三下午3點有什麼通識", {"weekday": [3], "hour_range": [15, 16], "kind": ["通識"]}, {}),
    ("禮拜二晚上7點的課", {"weekday": [2], "hour_range": [19, 20]}, {}),
    ("星期四早上10點到12點有空", {"weekday": [4], "hour_range": [10, 12]}, {}),
    ("週五下午2到4點有沒有選修", {"weekday": [5], "hour_range": [14, 16], "kind": ["選修"]}, {}),
    ("下午3點以後的體育課", {"hour_range": [15, 22], "kind": ["體育"]}, {}),
    ("週五下午3點以後沒課", {"weekday": [5], "hour_range": [15, 22]}, {}),   # free time, inside 15-22
    ("不要早上8點的課", {}, {"hour_range": [8, 9]}),
    ("早上10點前不要有課", {}, {"hour_range": [6, 10]}),
    ("週一 8:00 的課", {"weekday": [1], "hour_range": [8, 9]}, {}),
    ("晚上六點半的課", {"hour_range": [18, 19]}, {}),
    ("中午12點到下午2點有課嗎", {"hour_range": [12, 14]}, {}),
    ("3-5點有沒有3學分的課", {"hour_range": [15, 17], "point": 3.0}, {}),
    ("星期二8點的英文授課", {"weekday": [2], "hour_range": [8, 9], "course_lang": ["英文"]}, {}),
    ("想找輕鬆一點、週四下午4點的通識", {"weekday": [4], "hour_range": [16, 17], "kind": ["通識"]}, {}),
    ("週三 13:10 開始的課", {"weekday": [3], "hour_range": [13, 14]}, {}),
    ("第8節的課", {"hour_range": [17, 18]}, {}),
    ("還差2點學分，週一早上的課", {"weekday": [1], "hour_range": [8, 12]}, {}),
]


def test_clock_question_regression_set():
    for q, must, must_not in CLOCK_QUESTIONS:
        assert fx(q) == (must, must_not), (q, fx(q))


# 我不要 / 不想要 after the time, with only course words between, is an exclusion too (c008, lead p8
# 2026/12/08): 8:30 開始的課我不要 used to ask for 8:30 courses.
def test_trailing_refusal_negates_the_time():
    for q, must, must_not in [
        ("8:30 開始的課我不要，其他都可以", {}, {"hour_range": [8, 9]}),
        ("早上8點開始上課的我不要", {}, {"hour_range": [8, 9]}),
        ("晚上的課我不想要", {}, {"hour_range": [18, 24]}),
        ("下午3點以後的時段不想要", {}, {"hour_range": [15, 22]}),
        ("週三下午的課我不要了", {}, {"slot": [{"weekday": [3], "hour_range": [13, 18], "fit": "overlap"}]}),
        ("週五的課程我們都不要。", {}, {"weekday": [5]}),
        ("早上那種課我不要修", {}, {"hour_range": [8, 12]}),
    ]:
        got = extract(q)
        assert (got.must, got.must_not) == (must, must_not), (q, got.must, got.must_not)


def test_trailing_refusal_needs_to_be_about_the_time():
    """The refusal is about something else, or goes on: the time stays wanted."""
    for q, hours in [
        ("晚上的通識有期中考的我不要", [18, 24]),
        ("下午想修一門通識但期中考我不要", [13, 18]),
        ("早上的課我不要太硬的", [8, 12]),
        ("晚上的課我不想要分組", [18, 24]),
        ("下午的課，分組我不要", [13, 18]),
    ]:
        got = extract(q)
        assert got.must.get("hour_range") == hours and not got.must_not, (q, got.must, got.must_not)


if __name__ == "__main__":
    run(globals())
