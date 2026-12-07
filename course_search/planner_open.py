"""A shorter planner for the open fields only; rules (src/v5/slots.py) fill the closed ones.

Phase 1 showed the planner's weekday / time / language / credit / kind output is better
replaced than merged (policy rules beat fill), so the prompt no longer has to teach those
fields and the model no longer has to write them. Both halves of planner latency shrink:
prefill (fewer prompt tokens) and decode (no must / must_not objects).

From scheduling_test v5.0（2dd2834） src/v5/planner_open.py, unchanged except that the call goes
through the OpenAI-compatible endpoint (course_search.llm), as every LLM call in this repo does, and
the primary / fallback router (course_search.planner_route) picks the endpoint.
"""

from __future__ import annotations

from course_search import planner_route
from course_search.llm import ChatResult, parse_json_object
from course_search.condition_result import ConditionResult
from course_search.planner import ASPECTS, Plan, grounded_prefs, with_assessment
from course_search.slots import clean_units, extract

# examples written for this prompt, none taken from the R-set, T1 or T2. They also lengthen the fixed
# prefix past Ollama's cache checkpoint so that only the query is prefilled (LAB_NOTEBOOK 07:55)
EXAMPLES = [
    ("想找跟人工智慧倫理有關的課，最好老師教得清楚",
     '{"need": "人工智慧倫理", "named_course": null, "named_teacher": null, "unit": [], "prefs": [{"aspect": "teaching", "want": "high"}], "intents": ["search"]}'),
    ("陳大文的總體經濟學會點名嗎",
     '{"need": "", "named_course": "總體經濟學", "named_teacher": "陳大文", "unit": [], "prefs": [{"aspect": "attendance", "want": "low"}], "intents": ["lookup", "review"]}'),
    ("外院可以修會計系開的財務報表分析嗎",
     '{"need": "財務報表分析", "named_course": null, "named_teacher": null, "unit": ["會計"], "prefs": [], "intents": ["search", "eligibility"]}'),
    ("有沒有涼一點但真的學得到東西的通識",
     '{"need": "", "named_course": null, "named_teacher": null, "unit": [], "prefs": [{"aspect": "workload", "want": "low"}, {"aspect": "usefulness", "want": "high"}], "intents": ["search"]}'),
    ("想學 Python 爬蟲，資科系以外的人修得到嗎",
     '{"need": "Python 爬蟲", "named_course": null, "named_teacher": null, "unit": [], "prefs": [], "intents": ["search", "eligibility"]}'),
    ("想學韓文，有推薦的入門課嗎",
     '{"need": "韓文入門", "named_course": null, "named_teacher": null, "unit": [], "prefs": [], "intents": ["search"]}'),
    ("這學期必修很重，想找一門輕鬆的課",
     '{"need": "", "named_course": null, "named_teacher": null, "unit": [], "prefs": [{"aspect": "workload", "want": "low"}], "intents": ["search"]}'),
    ("政治系開的國際關係導論好過嗎",
     '{"need": "", "named_course": "國際關係導論", "named_teacher": null, "unit": ["政治"], "prefs": [{"aspect": "difficulty", "want": "low"}], "intents": ["lookup", "review"]}'),
    ("想修行銷但不想分組報告",
     '{"need": "行銷", "named_course": null, "named_teacher": null, "unit": [], "prefs": [{"aspect": "group_work", "want": "low"}], "intents": ["search"]}'),
    ("想找上課會討論、不是老師一直講的哲學課",
     '{"need": "哲學", "named_course": null, "named_teacher": null, "unit": [], "prefs": [{"aspect": "interaction", "want": "high"}], "intents": ["search"]}'),
    ("哪些通識很熱門、一階很難選上",
     '{"need": "", "named_course": null, "named_teacher": null, "unit": [], "prefs": [{"aspect": "popularity", "want": "high"}], "intents": ["search", "enroll_chance"]}'),
    ("這門要怎麼加簽，老師會回信嗎",
     '{"need": "", "named_course": null, "named_teacher": null, "unit": [], "prefs": [], "intents": ["out_of_scope"]}'),
]

OPEN_PROMPT = """你是政大選課助理的查詢規劃器。把學生的一句話拆成 JSON：
- need：想學的主題或內容，去掉時間、語言、學分、系所、課別、評價詞、老師名、課名；沒有就空字串。
- named_course：明確提到的課名，沒有就 null。 named_teacher：明確提到的老師姓名，沒有就 null。
- unit：學生要找某個系開的課時，填系所簡稱如 ["法律"]；學生在說自己是外院、外系、非本系、某系的人時不算，填 []。
- prefs：偏好 {"aspect", "want": "low"|"high"}，aspect 限 workload（涼＝low）、grading（甜＝high）、difficulty、attendance（點名）、group_work（分組）、teaching、usefulness、popularity（熱門）、interaction（只在學生明說討論、互動、純講授、老師一直講這類字時才填，互動多＝high，純講授＝low；授課語言等其他條件不要推成 interaction）。
- intents：search、lookup、review、eligibility、enroll_chance、compare、out_of_scope，可多選。

範例
查詢：週三下午有沒有不用分組的英文授課通識，不要早八
{"need": "", "named_course": null, "named_teacher": null, "unit": [], "prefs": [{"aspect": "group_work", "want": "low"}], "intents": ["search"]}
查詢：非法律系想修法律系開的民法入門
{"need": "民法入門", "named_course": null, "named_teacher": null, "unit": ["法律"], "prefs": [], "intents": ["search", "eligibility"]}
查詢：王小明的統計學甜嗎
{"need": "", "named_course": "統計學", "named_teacher": "王小明", "unit": [], "prefs": [{"aspect": "grading", "want": "high"}], "intents": ["lookup", "review"]}
""" + "\n".join(f"查詢：{q}\n{a}" for q, a in EXAMPLES) + """

查詢：{query}"""


OPEN_SCHEMA = {"type": "object", "properties": {
    "need": {"type": "string"}, "named_course": {"type": ["string", "null"]},
    "named_teacher": {"type": ["string", "null"]}, "unit": {"type": "array", "items": {"type": "string"}},
    "prefs": {"type": "array", "items": {"type": "object", "properties": {
        "aspect": {"type": "string"}, "want": {"type": "string"}}, "required": ["aspect", "want"]}},
    "intents": {"type": "array", "items": {"type": "string"}}},
    "required": ["need", "named_course", "named_teacher", "unit", "prefs", "intents"]}


def to_plan(d: dict | None, query: str, units: set[str], seconds: float) -> Plan:
    """LLM fields + rule conditions; d is None when the reply had no JSON object."""
    rules = extract(query)
    must = dict(rules.must)
    if d is None:
        return with_assessment(Plan(need=query, cond=ConditionResult(must=must, must_not=rules.must_not),
                                    seconds=seconds, ok=False), query)
    unit = clean_units([str(u) for u in d.get("unit") or [] if str(u).strip()], query, units)
    if unit:
        must["unit"] = unit
    prefs = grounded_prefs([p for p in d.get("prefs") or [] if isinstance(p, dict) and p.get("aspect") in ASPECTS
                            and p.get("want") in ("low", "high")], query)
    p = Plan(need=(d.get("need") or "").strip(), named_course=d.get("named_course") or None,
             named_teacher=d.get("named_teacher") or None,
             cond=ConditionResult(must=must, must_not=rules.must_not), prefs=prefs,
             intents=[i for i in d.get("intents") or [] if isinstance(i, str)], seconds=seconds)
    return with_assessment(p, query)


def plan_open(query: str, model: str, units: set[str], options: dict | None = None) -> tuple[Plan, ChatResult]:
    """model is the primary endpoint's; when it cannot answer, planner_route sends the same prompt to
    the fallback endpoint (its own model). options are Ollama-only and have no effect here."""
    routed = planner_route.get_router().chat(
        [{"role": "user", "content": OPEN_PROMPT.replace("{query}", query)}], fmt=OPEN_SCHEMA, model=model)
    res = routed.result
    return to_plan(parse_json_object(res.content), query, units, res.seconds), res
