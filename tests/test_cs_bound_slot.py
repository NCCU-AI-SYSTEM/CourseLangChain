"""A weekday and a time of day said together bind to one session (fix/weekday-bound-slot).

    uv run python -m tests.test_cs_bound_slot

Decisions this file pins (user via lead p8, 2026/12/07):
- 週五下午3點以後沒課 / 週五下午沒課 / 週五下午有空 mean the student is free then: find courses
  in that window, on that day. One session must fall inside the window (fit within); the course's
  other sessions do not matter.
- Plain positive phrasing (星期一晚上的通識, 五567) binds to one session too, by overlap.
- 週五下午不要排課 excludes courses with a session on Friday afternoon; 週五不要排課 and 早上不要有課
  stay as they were.
- 沒課 followed by 的 describes the course (星期四沒課的課), and so does a clause asking 哪…; 的同學,
  的人 and 的學生 are the student and read as free time.
"""
from types import SimpleNamespace

from course_search.condition_result import ConditionResult
from course_search.conditions import check, satisfies
from course_search.pipeline import RELAX_ORDER, Config, V4Search
from course_search.planner import Plan
from course_search.slots import extract
from tools.retrieve import _has, _want
from tests._runner import run


def S(days, lo, hi, fit="overlap"):
    return {"weekday": days, "hour_range": [lo, hi], "fit": fit}


def _ex(q):
    c = extract(q)
    return c.must, c.must_not


# ── extraction ───────────────────────────────────────────────────────────────
FREE_TIME = [
    ("週五下午3點以後沒課", {"weekday": [5], "slot": [S([5], 15, 22, "within")]}),
    ("週五下午沒課", {"weekday": [5], "slot": [S([5], 13, 18, "within")]}),
    ("週五下午有空", {"weekday": [5], "slot": [S([5], 13, 18, "within")]}),
    ("週五下午空堂", {"weekday": [5], "slot": [S([5], 13, 18, "within")]}),
    ("週五晚上有時間", {"weekday": [5], "slot": [S([5], 18, 24, "within")]}),
    ("我週五下午都沒課想找通識", {"weekday": [5], "slot": [S([5], 13, 18, "within")], "kind_ge": ["通識"]}),
    ("週五下午沒課的同學可以修什麼", {"weekday": [5], "slot": [S([5], 13, 18, "within")]}),
    ("週五下午沒課的人", {"weekday": [5], "slot": [S([5], 13, 18, "within")]}),
    ("週五沒課的學生可以修什麼", {"weekday": [5]}),
    ("週五沒課", {"weekday": [5]}),
    ("二 34 跟四 34 都空著，可以填什麼",
     {"weekday": [2, 4], "slot": [S([2], 10, 12, "within"), S([4], 10, 12, "within")]}),
]


def test_free_time_asks_for_that_window():
    for q, must in FREE_TIME:
        assert _ex(q) == (must, {}), (q, _ex(q))


def test_plain_day_and_time_bind_by_overlap():
    for q, must in [
        ("星期一晚上的通識", {"weekday": [1], "slot": [S([1], 18, 24)], "kind_ge": ["通識"]}),
        ("週三下午 涼課", {"weekday": [3], "slot": [S([3], 13, 18)]}),
        ("五567的課", {"weekday": [5], "slot": [S([5], 14, 17)]}),
        ("一 D56 這個時段有沒有外院可以修的課", {"weekday": [1], "slot": [S([1], 13, 16)]}),
        ("週二或週四下午的課", {"weekday": [2, 4], "slot": [S([2, 4], 13, 18)]}),
        ("週一到週三晚上", {"weekday": [1, 2, 3], "slot": [S([1, 2, 3], 18, 24)]}),
        ("週五下午2到4點有沒有選修", {"weekday": [5], "slot": [S([5], 14, 16)], "kind": ["選修"]}),
    ]:
        assert _ex(q) == (must, {}), (q, _ex(q))


def test_excluding_a_day_and_time_excludes_that_window_only():
    for q, must, must_not in [
        ("週五下午不要排課", {}, {"slot": [S([5], 13, 18)]}),
        ("不要週五下午", {}, {"slot": [S([5], 13, 18)]}),
        ("晚上6點到10點不要排課", {}, {"hour_range": [18, 22]}),
        ("週一到週三下午都滿了，剩週四週五能排什麼", {"weekday": [4, 5]}, {"slot": [S([1, 2, 3], 13, 18)]}),
        ("週五不要排課", {}, {"weekday": [5]}),
        ("我週五想放假，有哪些選修不在週五", {"kind": ["選修"]}, {"weekday": [5]}),
        ("早上不要有課、週五不要有課", {}, {"hour_range": [8, 12], "weekday": [5]}),
    ]:
        assert _ex(q) == (must, must_not), (q, _ex(q))


def test_free_time_only_at_the_start_of_the_clause():
    """Lead p8, 2026/12/07: only 我 / 我們 / 只有 / 只剩 / 剩下 may come before the day. Later in the
    clause 沒課 describes the course: 找政治學基礎的課 星期四沒課 excludes Thursday (2026/11/30)."""
    for q, must in [
        ("我們週五下午沒課", {"weekday": [5], "slot": [S([5], 13, 18, "within")]}),
        ("只剩週五下午有空", {"weekday": [5], "slot": [S([5], 13, 18, "within")]}),
        ("剩下週三下午空堂", {"weekday": [3], "slot": [S([3], 13, 18, "within")]}),
        ("只有週二跟週四有空", {"weekday": [2, 4]}),
    ]:
        assert _ex(q) == (must, {}), (q, _ex(q))
    for q, must, must_not in [
        ("找政治學基礎的課 星期四沒課", {}, {"weekday": [4]}),
        ("想找通識 週五下午沒課", {"kind_ge": ["通識"]}, {"slot": [S([5], 13, 18)]}),
    ]:
        assert _ex(q) == (must, must_not), (q, _ex(q))


def test_no_class_describing_the_course_stays_negative():
    for q, must, must_not in [
        ("哪門星期二下午沒課", {}, {"slot": [S([2], 13, 18)]}),
        ("週五下午沒課的課", {}, {"slot": [S([5], 13, 18)]}),
        ("星期四沒課的課", {}, {"weekday": [4]}),
        ("哪門星期二沒課", {}, {"weekday": [2]}),
        ("找政治學基礎的課 星期四下午沒課", {}, {"slot": [S([4], 13, 18)]}),   # not at the clause's start
    ]:
        assert _ex(q) == (must, must_not), (q, _ex(q))


def test_a_negated_time_next_to_a_bound_slot_stays_apart():
    """T1 (2026/11/02): 不要早八 negates 早八 only, not 週二下午."""
    must, must_not = _ex("週二下午有2學分程式設計或網頁製作入門課嗎不要早八")
    assert must == {"weekday": [2], "slot": [S([2], 13, 18)], "point": 2.0}
    assert must_not == {"hour_range": [8, 9]}


DAY = [0, 24]   # a day said without a time next to a slot: the whole day (p16 MEDIUM-2)


def test_free_time_in_other_word_orders():
    """p16 HIGH-1: 我 / 剛好 between the time and 沒課 is still free time, not an exclusion."""
    for q in ("週五下午我沒課", "週五下午我也沒課", "週五下午剛好沒課", "週五下午我們都沒課"):
        assert _ex(q) == ({"weekday": [5], "slot": [S([5], 13, 18, "within")]}, {}), (q, _ex(q))


def test_busy_words_exclude():
    """p16 MEDIUM-1: 要打工 / 要上班 / 要實習 / 沒空 / 有事 mark a time the student cannot attend."""
    for q, must, must_not in [
        # the busy time is on the free day (lead p8 LOW, P0 follow-ups; was every day's afternoon)
        ("我週五沒課但下午要打工", {"weekday": [5]}, {"slot": [S([5], 13, 18)]}),
        ("週五下午沒課但晚上要打工", {"weekday": [5], "slot": [S([5], 13, 18, "within")]}, {"slot": [S([5], 18, 24)]}),
        ("週五下午要打工", {}, {"slot": [S([5], 13, 18)]}),
        ("週五下午要上班", {}, {"slot": [S([5], 13, 18)]}),
        ("週五下午沒空", {}, {"slot": [S([5], 13, 18)]}),
        ("週五下午有事", {}, {"slot": [S([5], 13, 18)]}),
    ]:
        assert _ex(q) == (must, must_not), (q, _ex(q))


def test_a_day_without_a_time_beside_a_slot_keeps_the_whole_day():
    """p16 MEDIUM-2: 週二下午跟週四都可以 also takes any Thursday course."""
    for q, must in [
        ("週二下午跟週四都可以", {"weekday": [2, 4], "slot": [S([2], 13, 18), S([4], *DAY)]}),
        ("週三下午或週五的課", {"weekday": [3, 5], "slot": [S([3], 13, 18), S([5], *DAY)]}),
        ("週三下午有什麼通識，週五的也可以",
         {"weekday": [3, 5], "slot": [S([3], 13, 18), S([5], *DAY)], "kind_ge": ["通識"]}),
        ("週五下午沒課，週一也沒課", {"weekday": [1, 5], "slot": [S([5], 13, 18, "within"), S([1], *DAY)]}),
    ]:
        assert _ex(q) == (must, {}), (q, _ex(q))
    c = extract("週二下午跟週四都可以")
    assert satisfies(_meta((4, 9, 12)), c) and not satisfies(_meta((2, 9, 12)), c)
    assert _want("slot", [S([4], *DAY)]) == "星期四"


def test_morning_and_runs_of_days():
    """p16 LOW-1, LOW-2: 上午 is a time of day; 週一三五 is three days. 週三四點 is Wednesday at 4."""
    assert _ex("週四上午有空") == ({"weekday": [4], "slot": [S([4], 8, 12, "within")]}, {})
    assert _ex("週一三五下午有空") == ({"weekday": [1, 3, 5], "slot": [S([1, 3, 5], 13, 18, "within")]}, {})
    assert _ex("週二四的課") == ({"weekday": [2, 4]}, {})
    assert _ex("週三四點的課") == ({"weekday": [3], "slot": [S([3], 16, 17)]}, {})
    for q, want in [("十一點的課", [11, 12]), ("十二點", [12, 13]), ("下午兩點到四點", [14, 16]), ("三點的課", [15, 16])]:
        assert extract(q).must.get("hour_range") == want, (q, extract(q).must)
    for q in ("二十點", "三四點", "十三點"):   # not a Chinese hour the rules read; no condition
        assert "hour_range" not in extract(q).must, (q, extract(q).must)


# ── matching ─────────────────────────────────────────────────────────────────
def _meta(*sessions):
    return {"sessions": [{"weekday": d, "start": a, "end": b} for d, a, b in sessions]}


def test_one_session_must_hold_the_day_and_the_time():
    fri_after_3 = ConditionResult(must={"slot": [S([5], 15, 22, "within")]})
    assert not satisfies(_meta((5, 9, 12), (1, 15, 17)), fri_after_3)     # Friday, and 15-17, but apart
    assert satisfies(_meta((5, 15, 17)), fri_after_3)
    assert satisfies(_meta((5, 15, 17), (1, 9, 12)), fri_after_3)         # other sessions are listed too
    assert not satisfies(_meta((5, 14, 16)), fri_after_3)                 # starts before 15
    assert satisfies(_meta((5, 14, 16)), ConditionResult(must={"slot": [S([5], 15, 22)]}))   # overlap
    assert not satisfies(_meta(), fri_after_3)                            # 時間未定


def test_slots_in_one_list_are_alternatives():
    tue_or_thu = ConditionResult(must={"slot": [S([2], 10, 12, "within"), S([4], 10, 12, "within")]})
    assert satisfies(_meta((4, 10, 12)), tue_or_thu)
    assert not satisfies(_meta((3, 10, 12)), tue_or_thu)


def test_an_excluded_slot_drops_only_courses_in_it():
    no_fri_pm = ConditionResult(must_not={"slot": [S([5], 13, 18)]})
    assert satisfies(_meta((5, 9, 12)), no_fri_pm)
    assert satisfies(_meta((1, 14, 17)), no_fri_pm)
    assert not satisfies(_meta((5, 14, 17)), no_fri_pm)
    assert satisfies(_meta(), no_fri_pm)
    assert check(_meta((5, 14, 17)), no_fri_pm) == {"not:slot": False}


# ── relaxation and display ───────────────────────────────────────────────────
def test_the_window_is_relaxed_before_the_day():
    assert RELAX_ORDER.index("slot") < RELAX_ORDER.index("hour_range") < RELAX_ORDER.index("weekday")


def _course(cid, day, hours):
    meta = {"name": "哲學", "unit": "哲學系", "point": 3.0, "lang": "中文", "kind": 2, "lmt_kind": "",
            "sessions": [{"weekday": day, "start": hours[0], "end": hours[1]}]}
    course = SimpleNamespace(course_id=cid, name="哲學", teacher="李大華", evaluation="", note="", sub_num=cid[-9:])
    return SimpleNamespace(course=course, course_id=cid, meta=meta, grading={"items": []}, restrictions=[])


def test_no_course_in_the_window_keeps_the_day():
    """週五下午3點以後沒課, but the only Friday course is in the morning: give up the window, keep Friday."""
    cat = [_course("1151000000001", 5, (9, 12)), _course("1151000000002", 1, (15, 17))]
    s = V4Search(cat, doc_fn=lambda c: c.course.name, assess={})
    plan = Plan(need="哲學", cond=extract("週五下午3點以後沒課"))
    hits = s.search(plan, "週五下午3點以後沒課的哲學", 10, Config(rerank=False, relax_min=1, merge_offerings=False))
    assert [h.course_id for h in hits] == ["1151000000001"]
    assert hits[0].relaxed == ["slot"] and hits[0].violated == ["must:slot"]


def test_display():
    assert _want("slot", [S([5], 15, 22, "within")]) == "星期五 15–22 點內"
    assert _want("slot", [S([5], 13, 18)]) == "星期五 13–18 點"
    assert _want("slot", [S([2], 10, 12, "within"), S([4], 10, 12, "within")]) == "星期二 10–12 點內或星期四 10–12 點內"
    assert _has(_meta((5, 9, 12), (1, 15, 17)), "slot") == "星期五 9–12 點、星期一 15–17 點"
    assert _has(_meta(), "slot") == "時間未定"


if __name__ == "__main__":
    run(globals())
