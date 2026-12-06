"""course_facts_tool 的純函數:輸入檢查與輸出格式。零 I/O、零 LLM。

資料庫查詢在 `tools/course_facts.py`,這裡只決定「收什麼」與「怎麼寫給模型讀」。
安全邊界(課號格式、數量上限、欄位白名單)全在這一層,所以有單元測試釘住。

欄位的語意來自 CourseDataPrep 建的 v4 schema(來源 scheduling_test v5.0,2dd2834):
- v4.course        大綱結構化後的一列一課
- v4.eval_item     評分項目與比例
- v4.restriction   修課限制(type 的定義見 CourseDataPrep src/prep/v4/structured/prompts.py)
- v4.prereq        先修課名
- v4.aspect        面向分數 1–5(來源見 scheduling_test src/v4/aspects.py)
- v4.weekly        每週主題
"""
from __future__ import annotations

import re

MAX_IDS = 10
_ID_RE = re.compile(r"^\d{13}$")
_SPLIT_RE = re.compile(r"[,，、\s]+")

# 欄位白名單,也是輸出順序。basic 一定會查:沒有課名與老師,其他欄位沒辦法對應。
ALL_FIELDS: tuple[str, ...] = (
    "basic", "grading", "teaching", "aspects", "restrictions", "weekly", "ai_policy",
)
DEFAULT_FIELDS: tuple[str, ...] = ("basic", "grading", "teaching", "aspects", "restrictions")

_WEEKLY_LIMIT = 18
_TEXT_LIMIT = 60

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


def parse_course_ids(raw: str) -> tuple[list[str], list[str], int]:
    """切出合法課號(13 碼純數字,去重、保序、最多 MAX_IDS 門)、格式不對的片段、超過上限的門數。"""
    valid: list[str] = []
    bad: list[str] = []
    for part in _SPLIT_RE.split(raw or ""):
        if not part:
            continue
        if not _ID_RE.match(part):
            bad.append(part)
        elif part not in valid:
            valid.append(part)
    return valid[:MAX_IDS], bad, max(0, len(valid) - MAX_IDS)


def parse_fields(raw: str) -> tuple[tuple[str, ...], list[str]]:
    """白名單內的欄位(basic 一定在,依 ALL_FIELDS 排序)與白名單外的名稱。空字串用預設。"""
    asked = [f.strip() for f in _SPLIT_RE.split(raw or "") if f.strip()]
    if not asked:
        return DEFAULT_FIELDS, []
    unknown = [f for f in asked if f not in ALL_FIELDS]
    chosen = {"basic", *asked}
    return tuple(f for f in ALL_FIELDS if f in chosen), unknown


def _cut(text: object, limit: int = _TEXT_LIMIT) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


def _num(x: float | int | str | None) -> str:
    if x is None:
        return "?"
    f = float(x)
    return str(int(f)) if f.is_integer() else f"{f:g}"


def _basic(c: dict) -> list[str]:
    kind = c.get("ge_category") or c.get("kind_label") or "－"
    count, limit = c.get("enroll_count"), c.get("enroll_limit")
    people = f"{_num(count)}/{_num(limit)}" if limit else "－"
    lines = [
        f"- 老師: {c.get('teachers') or '－'}｜時間: {c.get('time_raw') or '未定'}"
        f"｜學分: {_num(c.get('credits'))}｜語言: {c.get('lang') or '－'}｜類別: {kind}",
        f"- 開課單位: {c.get('dept_name') or '－'}｜教室: {c.get('classroom_raw') or '－'}"
        f"｜選課結果人數/上限: {people}",
    ]
    if c.get("cancelled"):
        lines.append("- 狀態: 本學期停開")
    if c.get("url"):
        lines.append(f"- 大綱: {c['url']}")
    return lines


def _grading(c: dict, items: list[dict]) -> list[str]:
    if not items or not c.get("eval_reliable"):
        return ["- 評分: 大綱未註明"]
    parts = [f"{_cut(i.get('label'), 20)} {_num(i['pct'])}%" if i.get("pct") is not None
             else _cut(i.get("label"), 20) for i in items]
    return ["- 評分: " + "、".join(parts)]


def _teaching(c: dict) -> list[str]:
    parts = [f"{zh} {_num(c[k])}%" for k, zh in _TEACHING if c.get(k)]
    return ["- 授課: " + ("、".join(parts) if parts else "大綱未註明")]


def _aspects(scores: dict[str, float]) -> list[str]:
    parts = [f"{zh} {_num(scores[k])}（{src}）" for k, (zh, src) in _ASPECTS.items() if k in scores]
    if not parts:
        return ["- 面向分數: 沒有評鑑面向資料"]
    return ["- 面向分數(1–5,越大越多): " + "、".join(parts)]


def _restriction(r: dict) -> str:
    label = _RESTRICTION_TYPES.get(r.get("type") or "", r.get("type") or "其他")
    pol = _POLARITY.get(r.get("polarity") or "", "")
    hard = "硬性" if r.get("hard") else "說明"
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


def format_one(i: int, cid: str, d: dict, fields: tuple[str, ...]) -> str:
    c = d["course"]
    lines = [f"### {i}. {c.get('name') or '－'}｜course_id: {cid}"]
    for f in fields:
        if f == "basic":
            lines += _basic(c)
        elif f == "grading":
            lines += _grading(c, d.get("eval_items", []))
        elif f == "teaching":
            lines += _teaching(c)
        elif f == "aspects":
            lines += _aspects(d.get("aspects", {}))
        elif f == "restrictions":
            lines += _restrictions(d.get("restrictions", []), d.get("prereqs", []))
        elif f == "weekly":
            lines += _weekly(d.get("weekly", []))
        elif f == "ai_policy":
            lines += _ai_policy(c)
    return "\n".join(lines)


def format_facts(ids: list[str], data: dict[str, dict], fields: tuple[str, ...]) -> str:
    """照傳入順序輸出每門課;資料庫裡沒有的課號在最後列出。"""
    blocks = [format_one(i, cid, data[cid], fields)
              for i, cid in enumerate([x for x in ids if x in data], 1)]
    missing = [cid for cid in ids if cid not in data]
    if missing:
        blocks.append("本學期資料中沒有這些課號: " + "、".join(missing))
    return "\n\n".join(blocks)
