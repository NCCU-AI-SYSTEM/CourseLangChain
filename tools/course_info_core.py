"""course_info_tool 的純函數:輸入檢查與輸出格式。零 I/O、零 LLM。

資料庫查詢在 `tools/course_info_tool.py`,這裡只決定「收什麼」與「怎麼寫給模型讀」。
安全邊界(課號格式、數量上限、欄位白名單、只查本學期)全在這一層,所以有單元測試釘住。
來源是 feat/course-facts-tool 的 course_facts_tool(0e5b9e8)。

輸出格式的兩個約束:
- 每門課開頭五行(課程名稱、課程編號、授課老師、上課時間、學分)的鍵名與回覆核對
  (harness/grounding 的 parse_detail_blocks)相同,工具輸出與模型回覆用同一套解析。
- 其餘欄位都來自教師撰寫的大綱(原文,或 v4 從原文抽出的評分、限制、每週主題),
  整段包進外部資料標記(harness/untrusted.py);基本資料是資料庫欄位,放在標記外。

欄位的語意來自 CourseDataPrep 建的 course_struct schema(來源 scheduling_test v5.0,2dd2834):
- course_struct.course        大綱結構化後的一列一課
- course_struct.eval_item     評分項目與比例
- course_struct.restriction   修課限制(type 的定義見 CourseDataPrep src/prep/struct/structured/prompts.py)
- course_struct.prereq        先修課名
- course_struct.aspect        面向分數 1–5(來源見 scheduling_test src/v4/aspects.py)
- course_struct.weekly        每週主題
- public.course    大綱原文(objective、syllabus、textbook、evaluation、note、info)
"""
from __future__ import annotations

import json
import re

from harness.untrusted import wrap_untrusted
from tools.course_code import clean, is_course_id
from tools.course_info import PLACEHOLDER

MAX_IDS = 10
_SPLIT_RE = re.compile(r"[,，、;；\s]+")

# 欄位白名單,也是輸出順序。basic 一定會查:沒有課名與老師,其他欄位沒辦法對應。
# 大綱原文的欄位最後,篇幅最大。
ALL_FIELDS: tuple[str, ...] = (
    "basic", "grading", "teaching", "aspects", "restrictions", "weekly", "ai_policy",
    "objective", "content", "textbook", "evaluation", "note", "info",
)
# aspects 不在預設(使用者 2026/12/07 決定):來源包含教學評鑑,要了才給。
DEFAULT_FIELDS: tuple[str, ...] = ("basic", "grading", "teaching", "restrictions")

# 大綱原文:欄位名 -> (public.course 欄名, 標題)。欄名只會來自這張表,查詢端拿來組 SELECT。
SYLLABUS_FIELDS: dict[str, tuple[str, str]] = {
    "objective": ("objective", "課程目標"),
    "content": ("syllabus", "教學內容"),
    "textbook": ("textbook", "教科書"),
    "evaluation": ("evaluation", "評分方式(大綱原文)"),
    "note": ("note", "備註"),
    "info": ("info", "異動資訊"),
}
# 截斷長度沿用 course_detail_tool。大綱原文只給前 SYLLABUS_MAX_IDS 門:
# 6 段 × 800 字 × 10 門會把上下文塞滿。
SYLLABUS_TRUNCATE = 800
SYLLABUS_MAX_IDS = 3
_PLACEHOLDER_FIELDS = ("note", "info")
_SOURCE = "課綱(由授課教師撰寫)"
# 面向分數來自歷屆評鑑(LLM 摘要)、大綱與選課人數,不是教師寫的課綱;另包一段,轉述時說得出出處。
_ASPECT_SOURCE = "歷屆評鑑與選課人數整理"
_UNSTATED = "大綱未註明"

_WEEKLY_LIMIT = 18
_TEXT_LIMIT = 60
_LABEL_LIMIT = 40   # 評分項目名稱;20 字時模型會去猜「…」後面的內容(驗收 b1)

# 面向 -> (中文名, 來源)。只收 scheduling_test 人工核對過的面向(LAB_NOTEBOOK 2026/10/18):
# 評鑑抽出的 grading 3/3 不符、attendance 2/3 不符,所以 grading 不輸出,
# attendance 只用大綱的出席佔分。分數 1–5,越大代表該面向越多(負擔越重、越難、分組越多)。
_ASPECTS: dict[str, tuple[str, str]] = {
    "workload": ("負擔", "歷屆評鑑"),
    "difficulty": ("難度", "歷屆評鑑"),
    "teaching": ("教學評價", "歷屆評鑑"),
    "usefulness": ("實用", "歷屆評鑑"),
    "group_work": ("分組", "歷屆評鑑或大綱"),
    "attendance": ("出席佔分", "大綱"),
    "interaction": ("課堂互動", "大綱"),
    "popularity": ("熱門", "上學期選課人數"),
}

_TEACHING = (("teach_lecture", "講述"), ("teach_discussion", "討論"),
             ("teach_group", "小組"), ("teach_elearning", "數位"))

_RESTRICTION_TYPES = {
    "dept_only": "系所", "college_only": "學院", "grade_min": "年級", "degree_only": "學制",
    "status_only": "身分", "special_class": "專班", "cohort": "入學年度",
    "prerequisite": "先修或擋修", "no_repeat": "不得重複修習", "not_for_graduation": "不計畢業學分",
    "priority": "優先", "add_permit": "加簽", "first_class_mandatory": "第一堂必到",
    "capacity": "人數", "fee": "收費", "intensive": "密集或特定日期", "location": "上課地點",
    "english_taught": "授課語言", "pass_fail": "通過/不通過", "online": "遠距或線上",
    "joint_offering": "合開",
    # 下面幾種不在 LLM 補抽的類型表裡,是規則表(structured/rules.py)抽的
    "program": "學程或必修類群", "assigned": "灌檔或分派", "equipment": "自備設備",
    "schedule_info": "上課時間說明", "credit_rule": "抵免或認列", "extra_session": "實習或討論課",
    "teaching_staff": "授課師資", "open_to": "開放對象", "other": "其他",
}
_POLARITY = {"only": "限", "not": "不得", "info": ""}
# 修課資格不符就不能修的類別,對應 course_search/access.py SEVERITY 的 exclude(使用者 2026/10/19 議定)。
# 其他 hard 的限制(不得重複修習、不計畢業學分…)是修了以後的規定,不是資格。
_ELIGIBILITY = frozenset({"college_only", "status_only", "special_class", "degree_only", "grade_min"})
# 只是警告:限本系可加簽;灌檔不是你的班時自選名額少(access.py 的 warn)。
_WARN_LABEL = {"dept_only": "加簽可解", "assigned": "說明"}


def parse_course_ids(raw: str) -> tuple[list[str], list[str], int]:
    """切出合法課號(去重、保序、最多 MAX_IDS 門)、格式不對的片段、超過上限的門數。

    課號形狀以 tools/course_code 為準:科目代號可含大寫字母,小寫轉大寫。
    """
    valid: list[str] = []
    bad: list[str] = []
    for part in _SPLIT_RE.split(raw or ""):
        if not part:
            continue
        cid = clean(part)
        if not is_course_id(cid):
            bad.append(part)
        elif cid not in valid:
            valid.append(cid)
    return valid[:MAX_IDS], bad, max(0, len(valid) - MAX_IDS)


def parse_fields(raw: str) -> tuple[tuple[str, ...], list[str]]:
    """白名單內的欄位(basic 一定在,依 ALL_FIELDS 排序)與白名單外的名稱。空字串用預設。"""
    asked = [f.strip().lower() for f in _SPLIT_RE.split(raw or "") if f.strip()]
    if not asked:
        return DEFAULT_FIELDS, []
    unknown = [f for f in asked if f not in ALL_FIELDS]
    chosen = {"basic", *asked}
    return tuple(f for f in ALL_FIELDS if f in chosen), unknown


def split_term(ids: list[str], term: str) -> tuple[list[str], list[str]]:
    """(本學期的課號, 其他學期的課號)。term 是 4 碼學年學期,例如 "1151"。"""
    return [c for c in ids if c.startswith(term)], [c for c in ids if not c.startswith(term)]


def term_label(term: str) -> str:
    """ "1151" -> "115-1"。 """
    return f"{term[:-1]}-{term[-1]}"


def truncate(text: str | None, limit: int = SYLLABUS_TRUNCATE) -> str:
    """大綱原文的截斷,與 course_detail_tool 相同;沒寫時回 大綱未註明。"""
    s = (text or "").strip()
    if not s:
        return _UNSTATED
    return s if len(s) <= limit else s[:limit] + "…(已截斷)"


def _cut(text: object, limit: int = _TEXT_LIMIT) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


def _num(x: float | int | str | None) -> str:
    if x is None:
        return "?"
    f = float(x)
    return str(int(f)) if f.is_integer() else f"{f:g}"


def _one_line(value: object, empty: str = "－") -> str:
    """基本資料在標記外、會被回覆核對解析:值裡的換行收成空白,不能造出新的條列。"""
    return " ".join(str(value or "").split()) or empty


def _teachers(raw: object) -> str:
    """course_struct.course.teachers 是 JSON 陣列文字(["林基煌", "屠美亞"]),寫成 林基煌、屠美亞。"""
    text = str(raw or "").strip()
    if text.startswith("["):
        try:
            names = json.loads(text)
        except ValueError:
            names = None
        if isinstance(names, list):
            return _one_line("、".join(str(n).strip() for n in names if str(n).strip()))
    return _one_line(text)


def _basic(cid: str, c: dict) -> list[str]:
    kind = _one_line(c.get("ge_category") or c.get("kind_label"))
    count, limit = c.get("enroll_count"), c.get("enroll_limit")
    people = f"{_num(count)}/{_num(limit)}" if limit else "－"
    lines = [
        f"- 課程名稱：{_one_line(c.get('name'))}",
        f"- 課程編號：{cid}",
        f"- 授課老師：{_teachers(c.get('teachers'))}",
        f"- 上課時間：{_one_line(c.get('time_raw'), '未定')}",
        f"- 語言：{_one_line(c.get('lang'))}｜類別：{kind}｜開課單位：{_one_line(c.get('dept_name'))}"
        f"｜教室：{_one_line(c.get('classroom_raw'))}｜選課結果人數/上限：{people}",
    ]
    if c.get("credits") is not None:
        # 學分不明時不寫:回覆核對會把回覆的學分「更正」成這裡的值
        lines.insert(4, f"- 學分：{_num(c['credits'])}")
    if c.get("cancelled"):
        lines.append("- 狀態：本學期停開")
    if c.get("url"):
        lines.append(f"- 大綱：{_one_line(c['url'])}")
    return lines


def _grading(c: dict, items: list[dict]) -> list[str]:
    if not items or not c.get("eval_reliable"):
        return ["- 評分: 大綱未註明"]
    parts = [f"{_cut(i.get('label'), _LABEL_LIMIT)} {_num(i['pct'])}%" if i.get("pct") is not None
             else _cut(i.get("label"), _LABEL_LIMIT) for i in items]
    return ["- 評分: " + "、".join(parts)]


def _teaching(c: dict) -> list[str]:
    parts = [f"{zh} {_num(c[k])}%" for k, zh in _TEACHING if c.get(k)]
    return ["- 授課: " + ("、".join(parts) if parts else "大綱未註明")]


def _aspects(scores: dict[str, float]) -> list[str]:
    parts = [f"{zh} {_num(scores[k])}（{src}）" for k, (zh, src) in _ASPECTS.items() if k in scores]
    if not parts:
        return ["- 面向分數: 沒有評鑑面向資料"]
    return ["- 面向分數(1–5,越大越多): " + "、".join(parts)]


def _restriction_level(r: dict) -> str:
    """硬性:資格不符不能修。規定:修了以後的限制。加簽可解、說明:警告或資訊。"""
    kind = r.get("type") or ""
    if kind in _WARN_LABEL:
        return _WARN_LABEL[kind]
    if not r.get("hard"):
        return "說明"
    return "硬性" if kind in _ELIGIBILITY else "規定"


def _restriction(r: dict) -> str:
    label = _RESTRICTION_TYPES.get(r.get("type") or "", r.get("type") or "其他")
    pol = _POLARITY.get(r.get("polarity") or "", "")
    hard = _restriction_level(r)
    value = _cut(r.get("value"), 30)
    return f"{label}: {pol}{value}（{hard}）" if value else f"{label}（{hard}）"


def _restrictions(restr: list[dict], prereqs: list[dict]) -> list[str]:
    lines = ["- 修課限制: " + ("；".join(_restriction(r) for r in restr) if restr else "大綱未列")]
    if prereqs:
        names = list(dict.fromkeys(_cut(p.get("mention"), 20) for p in prereqs if p.get("mention")))
        lines.append("- 先修: " + "、".join(names))
    return lines


def _weekly(rows: list[dict]) -> list[str]:
    topics = [_cut(w.get("topic"), 40) for w in rows if w.get("topic")][:_WEEKLY_LIMIT]
    return ["- 每週主題: " + ("；".join(topics) if topics else "大綱未註明")]


def _ai_policy(c: dict) -> list[str]:
    return [f"- AI 使用規定: {_cut(c.get('ai_policy'), 40) or '大綱未註明'}"]


def _syllabus(d: dict, field: str) -> list[str]:
    column, title = SYLLABUS_FIELDS[field]
    text = (d.get("syllabus") or {}).get(column)
    if field in _PLACEHOLDER_FIELDS and text and PLACEHOLDER.match(str(text).strip()):
        text = None  # 「＠備註:無」這類佔位字
    body = truncate(text)
    return [f"- {title}：{body}"] if body == _UNSTATED else [f"- {title}：", body]


def _detail(c: dict, d: dict, fields: tuple[str, ...], with_syllabus: bool) -> list[str]:
    """basic 以外的欄位,照 fields 的順序。"""
    lines: list[str] = []
    for f in fields:
        if f == "grading":
            lines += _grading(c, d.get("eval_items", []))
        elif f == "teaching":
            lines += _teaching(c)
        elif f == "restrictions":
            lines += _restrictions(d.get("restrictions", []), d.get("prereqs", []))
        elif f == "weekly":
            lines += _weekly(d.get("weekly", []))
        elif f == "ai_policy":
            lines += _ai_policy(c)
        elif f in SYLLABUS_FIELDS and with_syllabus:
            lines += _syllabus(d, f)
    return lines


def format_one(cid: str, d: dict, fields: tuple[str, ...], with_syllabus: bool = True) -> str:
    """一門課:基本資料在外部資料標記外;大綱來的欄位包一段,面向分數另包一段。"""
    c = d["course"]
    parts = ["\n".join(_basic(cid, c))]
    detail = _detail(c, d, fields, with_syllabus)
    if detail:
        parts.append(wrap_untrusted("\n".join(detail), _SOURCE))
    if "aspects" in fields:
        parts.append(wrap_untrusted("\n".join(_aspects(d.get("aspects", {}))), _ASPECT_SOURCE))
    return "\n".join(parts)


def format_info(ids: list[str], data: dict[str, dict], fields: tuple[str, ...], *, term: str) -> str:
    """照傳入順序輸出本學期的課,課與課之間空一行;找不到的、其他學期的課號在最後分開列出。

    其他學期的課號就算 data 裡有也不輸出:agent 只查 contract 鎖定的學期。
    """
    current, other = split_term(ids, term)
    shown = [cid for cid in current if cid in data]
    missing = [cid for cid in current if cid not in data]
    blocks = [format_one(cid, data[cid], fields, with_syllabus=i < SYLLABUS_MAX_IDS)
              for i, cid in enumerate(shown)]
    cut = shown[SYLLABUS_MAX_IDS:]
    if cut and any(f in SYLLABUS_FIELDS for f in fields):
        blocks.append(f"大綱原文一次最多 {SYLLABUS_MAX_IDS} 門,後 {len(cut)} 門未附;"
                      "需要時再用這些課號查一次: " + "、".join(cut))
    if missing:
        blocks.append("找不到這些課號(本學期資料中沒有): " + "、".join(missing))
    if other:
        blocks.append(f"非本學期({term_label(term)})的課,這裡只查本學期,沒有提供資料: " + "、".join(other))
    return "\n\n".join(blocks)
