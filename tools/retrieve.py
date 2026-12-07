"""retrieve_tool — course candidate retrieval, returns 13-digit course_ids.

SEARCH_BACKEND picks the implementation (paths.py):

- legacy (default): BM25 + vector fused with RRF, conditions from text_to_sql_tool as sql_filter.
  - USE_SQLITE=false (the supported one): PostgreSQL, fused in SQL.
  - USE_SQLITE=true  (deprecated): data.db + faiss_index/, fused by EnsembleRetriever.
- v4: course_search (scheduling_test v5.0 setting). retrieve_tool(query, top_k) takes the
  student's sentence; the planner and rules read its conditions, the student's identity comes
  from session_profile. A GPU failure (out of memory, CUDA error) is answered by the same search
  on the CPU; when neither can answer the agent gets UNAVAILABLE. See _on_cpu and Cooldown.

Same line format in every backend, so parse_formatted_docs and the frontend's courses event
work unchanged. Data artifacts come from the course-data-prep repo.
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
from warnings import deprecated

from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from paths import (
    COURSES_JSONL,
    COURSE_SEMESTER,
    COURSE_YEAR,
    DATA_DB,
    FAISS_INDEX_DIR,
    SEARCH_BACKEND,
    SQLITE_DEPRECATION_MSG,
    USE_SQLITE,
)
from tools.course_code import is_course_id
from utils.zh_tokenize import tokenize

from .registry import register_tool
from .session_profile import TakenCourses, taken_courses_for
from .text_to_sql import resolve_filter

logger = logging.getLogger(__name__)

# 有成績單時多撈幾門:被排除的課空出來的名額要有人補上,否則 top_k=20 可能只剩十幾門
_TAKEN_MARGIN = 20
_TAKEN_NOTE_MAX = 10


def _taken_note(dropped: list[str]) -> str:
    """列出被排除的課,讓模型照實告訴使用者「這幾門你修過了」,而不是當成查不到。"""
    counts: dict[str, int] = {}
    for name in dropped:
        counts[name] = counts.get(name, 0) + 1
    parts = [f"{n}({c} 班)" if c > 1 else n for n, c in counts.items()]
    shown = "、".join(parts[:_TAKEN_NOTE_MAX])
    if len(parts) > _TAKEN_NOTE_MAX:
        shown += f" 等 {len(parts)} 門"
    return f"\n\n(已依使用者上傳的成績單排除修過或本學期已選的課:{shown})"

_MISSING_ARTIFACT_HINT = (
    "請先用 course-data-prep repo 產生檢索索引(faiss_index/ 與 courses.jsonl),"
    "並放到專案根目錄。"
)

_retriever = None
_retriever_lock = threading.Lock()


# ── SQLite / FAISS path (deprecated — do not add features here) ──────────────


def _load_documents(jsonl_path: str) -> list[Document]:
    docs: list[Document] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            docs.append(
                Document(page_content=row["page_content"], metadata=row["metadata"])
            )
    return docs


def _build_retriever():
    """Assemble the BM25 + FAISS RRF ensemble from prep's artifacts.

    Not a pickle: pickling the retriever would pin the class path, the langchain
    version and the embedding device, and loading it would execute arbitrary code.
    Rebuilding BM25 here also makes k adjustable per query (see _set_k).
    """
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings

    from paths import SQLITE_EMBED_MODEL

    docs = _load_documents(COURSES_JSONL)

    embeddings = HuggingFaceEmbeddings(
        model_name=SQLITE_EMBED_MODEL,
        model_kwargs={"device": "cpu"},
    )
    vectorstore = FAISS.load_local(
        FAISS_INDEX_DIR, embeddings, allow_dangerous_deserialization=True
    )

    bm25 = BM25Retriever.from_documents(docs, preprocess_func=tokenize)
    faiss_retriever = vectorstore.as_retriever()
    return EnsembleRetriever(retrievers=[bm25, faiss_retriever], weights=[0.5, 0.5])


def _get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = _build_retriever()
    return _retriever


def _set_k(ensemble, k: int) -> None:
    """Propagate top_k to both sub-retrievers.

    k=5 used to be baked into the pickle, so scheduling silently got ~10 candidates
    even though the prompt asks for top_k=20.
    """
    for sub in ensemble.retrievers:
        if hasattr(sub, "search_kwargs"):  # FAISS VectorStoreRetriever
            sub.search_kwargs["k"] = k
        else:  # BM25Retriever
            sub.k = k


def _dict_factory(cursor, row):
    return {col[0]: row[idx] for idx, col in enumerate(cursor.description)}

# 時間是原始代碼,附在結果後面而不是寫進工具說明 —— 讀它的時候要跟資料在同一則訊息裡,
# 呼叫工具之前看到沒有用。
_TIME_LEGEND = (
    "\n\n(時間代碼:星期+節次,一個字串可含多組。"
    "A=06-07 B=07-08 1=08-09 2=09-10 3=10-11 4=11-12 C=12-13 D=13-14 "
    "5=14-15 6=15-16 7=16-17 8=17-18 E=18-19 F=19-20 G=20-21 H=21-22。"
    "早上=1-4、中午=C,D、下午=5-8、晚上=E-H。"
    "例:三234=星期三 09:00-12:00 上午;一12三EFG=星期一 08:00-10:00 和星期三 18:00-21:00;"
    "未定或彈性=無固定時間。)"
)


def _format_docs(docs, top_k: int) -> str:
    lines: list[str] = []
    for i, doc in enumerate(docs[:top_k], 1):
        m = doc.metadata
        lines.append(
            f"{i}. {m.get('name', 'N/A')}"
            f"｜course_id: {m.get('id', 'N/A')}"
            f"｜時間: {m.get('time', 'N/A')}"
            f"｜老師: {m.get('teacher', 'N/A')}"
            f"｜學分: {m.get('point', 'N/A')}"
        )
    return "\n".join(lines)


def _format_rows(rows, top_k: int) -> str:
    lines: list[str] = []
    for i, row in enumerate(rows[:top_k], 1):
        lines.append(
            f"{i}. {row.get('name', 'N/A')}"
            f"｜course_id: {row.get('id', 'N/A')}"
            f"｜時間: {row.get('time', 'N/A') or row.get('time_raw', 'N/A')}"
            f"｜老師: {row.get('teacher', 'N/A')}"
            f"｜學分: {row.get('point', 'N/A')}"
        )
    return "\n".join(lines)


# 與上面兩個 formatter 成對的反向解析(兩者輸出格式相同,所以一個 regex 就夠)。
# main.py 的 astream 攔到 on_tool_end 後用它把「給 LLM 讀的文字」還原成結構化候選,
# 經 SSE 側通道送前端畫「加入課表」按鈕 —— course_id 因此完全不經 LLM 轉述。
# 刻意不改 formatter 的回傳型別(tool 契約是回 str);三者相鄰擺放,格式一改就會一起看到。
_LINE_RE = re.compile(
    r"^\s*\d+\.\s*(?P<name>.*?)"
    r"｜course_id:\s*(?P<course_id>\S+?)"
    r"｜時間:\s*(?P<time>.*?)"
    r"｜老師:\s*(?P<teacher>.*?)"
    r"｜學分:\s*(?P<credits>.*?)\s*$"
)


def parse_formatted_docs(text: str) -> list[dict]:
    """把 retrieve_tool 的輸出解析回結構化課程清單;解析不到的行直接略過。

    只收合乎 tools/course_code.COURSE_ID 的 course_id(13 碼,科目代號可含大寫字母,
    例 1151044M01001):工具也可能回「找不到符合條件的課程。」或
    「ERROR: ...」,那些行對不上格式就自然被濾掉,不會送出半成品給前端。
    """
    courses: list[dict] = []
    for line in (text or "").splitlines():
        m = _LINE_RE.match(line)
        if not m:
            continue
        course_id = m.group("course_id")
        if not is_course_id(course_id):
            continue
        courses.append(
            {
                "course_id": course_id,
                "name": m.group("name").strip(),
                "time": m.group("time").strip(),
                "teacher": m.group("teacher").strip(),
                "credits": m.group("credits").strip(),
            }
        )
    return courses


def _bm25_over_sql_sqlite(keyword: str, sql_filter: str, top_k: int) -> list:
    conn = sqlite3.connect(DATA_DB)
    conn.row_factory = _dict_factory
    sem = (COURSE_YEAR, COURSE_SEMESTER)
    try:
        try:
            rows = conn.execute(
                f"SELECT * FROM COURSE WHERE y = ? AND s = ? AND ({sql_filter})", sem
            ).fetchall()
        except sqlite3.Error:
            rows = conn.execute(
                "SELECT * FROM COURSE WHERE y = ? AND s = ?", sem
            ).fetchall()
    finally:
        conn.close()
    if not rows:
        return []
    docs = [
        Document(
            page_content=f"課程名稱是{r.get('name', '')}, 上課時間是{r.get('time', '')}, "
            f"這堂課的老師是{r.get('teacher', '')}",
            metadata=r,
        )
        for r in rows
    ]
    bm25 = BM25Retriever.from_documents(docs, preprocess_func=tokenize)
    bm25.k = min(top_k, len(docs))
    return bm25.invoke(keyword)


@deprecated(SQLITE_DEPRECATION_MSG)
def _sqlite_retrieve(keyword: str, top_k: int, sql_filter: str) -> str:
    if sql_filter:
        docs = _bm25_over_sql_sqlite(keyword, sql_filter, top_k)
    else:
        with _retriever_lock:
            retriever = _get_retriever()
            _set_k(retriever, top_k)
            docs = retriever.invoke(keyword)
    if not docs:
        return "找不到符合條件的課程。"
    return _format_docs(docs, top_k) + _TIME_LEGEND


# ── PostgreSQL path ───────────────────────────────────────────────────────────

_DUP_FACTOR = 8
# course_chunk holds ~10 rows per course, so the vector side has to scan deeper
# than the BM25 side to surface the same number of distinct courses.
_CHUNK_FACTOR = 16

_encoder = None
_encoder_lock = threading.Lock()
_pg_has_vectors: bool | None = None


def _get_encoder():
    """Query encoder. Must be the same model prep used to fill the table.

    contract.yaml + check_contract() enforce that: a different model produces
    incomparable vectors, and retrieval fails silently rather than erroring.
    """
    global _encoder
    if _encoder is None:
        with _encoder_lock:
            if _encoder is None:
                import os

                from sentence_transformers import SentenceTransformer

                from paths import EMBED_MODEL

                device = os.getenv("EMBED_DEVICE", "cpu")
                logger.info("loading query encoder %s on %s", EMBED_MODEL, device)
                _encoder = SentenceTransformer(EMBED_MODEL, device=device)
    return _encoder


def _encode_query(keyword: str) -> str:
    vec = _get_encoder().encode(keyword, show_progress_bar=False)
    return "[" + ",".join(map(str, vec.tolist())) + "]"


def _check_pg_vectors(cur) -> bool:
    global _pg_has_vectors
    if _pg_has_vectors is None:
        cur.execute("SELECT EXISTS (SELECT 1 FROM public.course_chunk WHERE embedding IS NOT NULL)")
        _pg_has_vectors = bool(cur.fetchone()[0])
        if not _pg_has_vectors:
            logger.warning(
                "PostgreSQL 沒有任何 embedding,退回純 BM25 檢索。"
                "要拿到混合檢索請用 course-data-prep 跑 embed。"
            )
    return _pg_has_vectors


# `|||` is OR; the default `@@@` is AND and returns 0 rows for conversational queries.
_RRF_SQL = """
WITH bm25_raw AS (
    SELECT id, pdb.score(pk) AS score
    FROM public.course
    WHERE content_text ||| %(bm25_q)s
      AND y = %(year)s AND s = %(sem)s
      {filter}
    ORDER BY score DESC
    LIMIT %(raw)s
),
bm25 AS (
    SELECT id, RANK() OVER (ORDER BY MAX(score) DESC) AS rk
    FROM bm25_raw GROUP BY id
    ORDER BY rk LIMIT %(cand)s
),
vec_raw AS (
    -- One row per chunk, so this LIMIT counts chunks rather than courses —
    -- hence its own, larger budget. vec below collapses them with MIN(dist):
    -- a course ranks by its single best-matching section.
    SELECT k.course_id AS id, k.embedding <=> %(qvec)s::vector AS dist
    FROM public.course_chunk k
    JOIN public.course c ON c.id = k.course_id
    WHERE c.y = %(year)s AND c.s = %(sem)s
      AND k.embedding IS NOT NULL
      {filter}
    ORDER BY dist
    LIMIT %(vec_raw)s
),
vec AS (
    SELECT id, RANK() OVER (ORDER BY MIN(dist)) AS rk
    FROM vec_raw GROUP BY id
    ORDER BY rk LIMIT %(cand)s
)
SELECT * FROM (
    SELECT DISTINCT ON (c.id)
           c.id, c.name, c.time_raw AS time, c.teacher, c.point,
           COALESCE(1.0 / (%(rrf_k)s + b.rk), 0)
         + COALESCE(1.0 / (%(rrf_k)s + v.rk), 0) AS rrf
    FROM bm25 b
    FULL OUTER JOIN vec v ON b.id = v.id
    JOIN public.course c ON c.id = COALESCE(b.id, v.id)
    ORDER BY c.id
) t
ORDER BY rrf DESC
LIMIT %(top_k)s
"""

_BM25_ONLY_SQL = """
WITH raw AS (
    SELECT id, pdb.score(pk) AS score
    FROM public.course
    WHERE content_text ||| %(bm25_q)s
      AND y = %(year)s AND s = %(sem)s
      {filter}
    ORDER BY score DESC
    LIMIT %(raw)s
),
best AS (
    SELECT id, MAX(score) AS score FROM raw GROUP BY id ORDER BY score DESC LIMIT %(top_k)s
)
SELECT * FROM (
    SELECT DISTINCT ON (c.id)
           c.id, c.name, c.time_raw AS time, c.teacher, c.point, b.score
    FROM best b JOIN public.course c ON c.id = b.id
    ORDER BY c.id
) t
ORDER BY score DESC
LIMIT %(top_k)s
"""


def _pg_retrieve(
    keyword: str,
    top_k: int,
    where: str,
    filter_params: dict,
    taken: TakenCourses | None = None,
) -> str:
    import psycopg2
    import psycopg2.extras

    from paths import DATABASE_URL, RRF_CANDIDATES, RRF_K

    # where 來自 constraints_to_where:字串值已是 %(f_xxx)s 佔位,不能再把 % 跳脫。
    # 加括號讓整串條件跟前面的學期鎖是 AND 關係,不會被條件裡的 OR 拆開。
    filter_sql = f" AND ({where})" if where else ""

    params = {
        **filter_params,
        "bm25_q": keyword,
        "year": COURSE_YEAR,
        "sem": COURSE_SEMESTER,
        "top_k": top_k + (_TAKEN_MARGIN if taken else 0),
        "cand": RRF_CANDIDATES,
        "raw": RRF_CANDIDATES * _DUP_FACTOR,
        "vec_raw": RRF_CANDIDATES * _CHUNK_FACTOR,
        "rrf_k": RRF_K,
    }

    conn = psycopg2.connect(DATABASE_URL)
    cur = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)
    try:
        if _check_pg_vectors(cur):
            params["qvec"] = _encode_query(keyword)
            cur.execute(_RRF_SQL.format(filter=filter_sql), params)
        else:
            cur.execute(_BM25_ONLY_SQL.format(filter=filter_sql), params)
        rows = cur.fetchall()
    finally:
        cur.close()
        conn.close()

    # 已修 / 本學期已選的課在這裡濾掉,模型根本看不到 —— 不靠它自己比對課號
    dropped: list[str] = []
    if taken:
        kept = []
        for r in rows:
            if taken.matches(r["id"], r["name"]):
                dropped.append(r["name"])
            else:
                kept.append(r)
        rows = kept
    note = _taken_note(dropped) if dropped else ""

    if not rows:
        return "找不到符合條件的課程。" + note
    return _format_rows(rows, top_k) + note + _TIME_LEGEND


# ── v4 path (SEARCH_BACKEND=v4, course_search) ──────────────────────────────────

_engine = None
_engine_lock = threading.Lock()

_RELAX_ZH = {"unit": "系所", "kind": "課別", "kind_ge": "通識", "point": "學分", "lmt_kind": "通識類別",
             "hour_range": "時段",
             "slot": "星期與時段", "weekday": "星期", "course_lang": "授課語言"}
# review / syllabus aspects (1-5) the planner's prefs name; low / high as the student means them
_ASPECT_ZH = {"workload": "負擔", "grading": "給分", "difficulty": "難度", "attendance": "點名", "group_work": "分組",
              "teaching": "教學評價", "usefulness": "實用", "popularity": "熱門", "interaction": "互動"}
_WANT_ZH = {"low": "低", "high": "高"}
# Flag kinds (course_search.access / eligibility / pipeline) as the student reads them
_FLAG_ZH = {
    "dept_only": "限本系（加簽可解）", "dept_or_minor": "限本系及輔系、雙主修", "assigned": "必修灌檔，非你的班（自選名額少）",
    "assigned_target": "必修灌檔", "level_target": "開給其他學制", "target": "開給其他系級", "allocated": "分派",
    "prerequisite": "有先修規定", "first_class": "第一堂課必須出席", "assessment_unknown": "大綱未註明評分方式",
}


def get_engine():
    """The course_search engine, loaded once (release check, e5, reranker on GPU)."""
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                from course_search.engine import CourseSearch

                from paths import (COURSE_SEMESTER, COURSE_YEAR, DATABASE_URL, V4_DEVICE, V4_EMBED_MODEL,
                                   V4_PLANNER_MODEL, V4_RERANK)

                _engine = CourseSearch.load(DATABASE_URL, V4_EMBED_MODEL, V4_PLANNER_MODEL, V4_DEVICE, V4_RERANK,
                                            semester=f"{COURSE_YEAR}-{COURSE_SEMESTER}")
    return _engine


def _hit_notes(hit) -> list[str]:
    flags = list(hit.flags) + list(hit.access.flags if hit.access else ())
    notes = []
    for f in flags:
        if f.kind == "named_teacher_missing" or f.level == "block":
            continue
        label = _FLAG_ZH.get(f.kind)
        if label is None:
            continue
        head = label.split("，")[0].split("（")[0]           # 必修灌檔，非你的班… -> 必修灌檔
        detail = f.detail.removeprefix(head).lstrip("：:，, ") if f.detail else ""
        text = f"{label}：{detail}" if detail and detail not in label else label
        if text not in notes:
            notes.append(text)
    return notes


def _zh(dims) -> str:
    """Dimension names, or check() clause keys (must:weekday / not:hour_range), as the student reads them."""
    out = []
    for d in dims:
        side, _, dim = d.rpartition(":")
        out.append(("避開" if side == "not" else "") + _RELAX_ZH.get(dim, dim))
    return "、".join(out)


def _plan_line(result) -> str:
    """The planner's reading of the sentence, so the agent can tell the student what was searched."""
    plan = result.plan
    parts = []
    if plan is not None:
        if plan.need:
            parts.append(f"主題={plan.need}")
        if plan.named_course:
            parts.append(f"指名課程={plan.named_course}")
        if plan.named_teacher:
            parts.append(f"指名老師={plan.named_teacher}")
        if plan.prefs:
            parts.append("偏好=" + "、".join(f"{_ASPECT_ZH.get(x['aspect'], x['aspect'])}{_WANT_ZH.get(x['want'], x['want'])}"
                                            for x in plan.prefs))
        if plan.intents:
            parts.append("意圖=" + "、".join(plan.intents))
    if result.planner_error:
        parts.append("規劃器沒有回應，只用原句與規則搜尋")
    return "規劃器解讀：" + ("｜".join(parts) if parts else "無特定條件")


_DAY_ZH = "一二三四五六日"
_ASSESS_VERB = ("要有", "不要")


def _days(days) -> str:
    return "星期" + "、".join(_DAY_ZH[d - 1] for d in sorted(days) if 1 <= d <= 7)


def _want(dim: str, value) -> str:
    """A condition value as the student reads it: [5] -> 星期五, 2.0 -> 2 學分."""
    if dim == "weekday":
        return _days(value)
    if dim == "hour_range":
        return f"{value[0]}–{value[1]} 點"
    if dim == "slot":   # within: a free window the whole session has to fit in
        return "或".join(_days(x["weekday"]) if x["hour_range"] == [0, 24]   # a whole day
                        else f"{_days(x['weekday'])} {x['hour_range'][0]}–{x['hour_range'][1]} 點"
                        + ("內" if x.get("fit") == "within" else "") for x in value)
    if dim == "point":
        return f"{float(value):g} 學分"
    if dim == "course_lang":
        return "、".join(value) + "授課"
    if dim == "unit":
        return "、".join(value) + "開的課"
    return "、".join(value) if isinstance(value, list) else str(value)


def _clause_want(plan, key: str) -> str:
    """must:weekday -> 星期五; not:hour_range -> 避開 13–18 點; assessment -> 不要期中考."""
    if key == "assessment":
        return "、".join([f"要有{x}" for x in plan.assess_must] + [f"不要{x}" for x in plan.assess_not])
    side, _, dim = key.rpartition(":")
    value = (plan.cond.must if side == "must" else plan.cond.must_not).get(dim)
    return ("避開 " if side == "not" else "") + _want(dim, value)


def _has(meta: dict, dim: str) -> str:
    """The course's own value on a dimension, for 未符合 notes."""
    from course_search.conditions import course_categories

    sessions = meta.get("sessions") or []
    if dim == "weekday":
        return _days({s["weekday"] for s in sessions}) if sessions else "時間未定"
    if dim == "hour_range":
        return "、".join(dict.fromkeys(f"{s['start']}–{s['end']} 點" for s in sessions)) or "時間未定"
    if dim == "slot":
        return "、".join(dict.fromkeys(f"{_days([s['weekday']])} {s['start']}–{s['end']} 點" for s in sessions)) \
            or "時間未定"
    if dim == "point":
        return f"{float(meta.get('point') or 0):g} 學分"
    if dim == "course_lang":
        return f"{meta.get('lang') or '未註明語言'}授課"
    if dim in ("kind", "kind_ge"):
        return "、".join(sorted(course_categories(meta))) or "未分類"
    if dim == "lmt_kind":
        return meta.get("lmt_kind") or "不屬於通識類別"
    if dim == "unit":
        return meta.get("unit") or "未註明"
    return ""


def _violation(plan, key: str, meta: dict) -> str:
    if key == "assessment":
        return f"評量（要求 {_clause_want(plan, key)}）"
    dim = key.rpartition(":")[2]
    return f"{_RELAX_ZH.get(dim, dim)}（要 {_clause_want(plan, key)}，這門 {_has(meta, dim)}）"


def _dim_want(plan, dim: str) -> str:
    """Every clause on one dimension: weekday must [5] -> 星期五."""
    if dim == "assessment":
        return _clause_want(plan, dim)
    keys = [f"must:{dim}"] * (dim in plan.cond.must) + [f"not:{dim}"] * (dim in plan.cond.must_not)
    return "、".join(_clause_want(plan, k) for k in keys)


_HARD_ZH = {"identity": "扣掉身分不能修的剩 {n} 門", "named_teacher": "限指名老師剩 {n} 門",
            "eligibility": "扣掉已修過或本學期已選、衝堂或年級不符的剩 {n} 門"}


def _condition_line(result) -> str:
    """How many courses each hard filter and each condition leaves, and what the ladder gave up
    (P0-1 / P0-3). When the hard filters leave nothing, only they are listed: no condition is to blame."""
    d, plan = result.diag, result.plan
    if d is None or not (d.steps or "no_candidates" in result.codes):
        return ""
    parts = []
    if d.hard:
        parts.append(f"全部 {d.total} 門")
        parts += [_HARD_ZH.get(name, name + " 後剩 {n} 門").format(n=n) for name, n in d.hard]
    if d.after_hard and d.alone:
        parts.append(f"符合全部條件 {d.full} 門")
        parts.append("各條件單獨：" + "、".join(f"{_dim_want(plan, dim)} {n} 門" for dim, n in d.alone.items()))
    if d.steps:
        parts.append("依序放寬：" + " → ".join(f"{_RELAX_ZH.get(dim, '評量' if dim == 'assessment' else dim)}"
                                          f"（剩 {n} 門）" for dim, n in d.steps))
    return "條件檢查：" + "｜".join(parts) if parts else ""


_PREMISE_LIST = 5


def _offered(o) -> str:
    return f"{o.name}（course_id {o.course_id}，{o.time_raw or '時間未定'}）"


def _premise_line(p) -> str:
    """Facts the reply opens with when the named teacher or course is wrong (P0-2). Course ids are
    written without the 「｜course_id:」 field, so parse_formatted_docs does not take them."""
    if p is None or not p.codes():
        return ""
    out = [f"{t} 本學期沒有開課" for t in p.teacher_missing]
    for t in p.teacher_not_teaching:
        own = p.teacher_courses.get(t, [])
        more = f" 等 {len(own)} 門" if len(own) > _PREMISE_LIST else ""
        out.append(f"{t} 本學期沒有開 {p.named_course}。{t} 本學期開的課："
                   + "、".join(_offered(o) for o in own[:_PREMISE_LIST]) + more)
    if p.course_offerings and (p.teacher_missing or p.teacher_not_teaching):
        teachers = list(dict.fromkeys(o.teacher for o in p.course_offerings if o.teacher))
        out.append(f"{p.named_course} 本學期的老師：{'、'.join(teachers[:8])}（共 {len(p.course_offerings)} 班）")
    if p.course_missing:
        out.append(f"{p.named_course} 本學期沒有開。"
                   + (f"名稱相近的課：{'、'.join(p.similar)}" if p.similar else "沒有名稱相近的課"))
    if p.course_cancelled:
        out.append(f"{p.named_course} 本學期停開")
    if p.course_missing or p.course_cancelled:   # P0-2: the teacher's actual courses (pY 2026/12/06)
        for t in p.teachers:
            own = p.teacher_courses.get(t, [])
            if own and t not in p.teacher_not_teaching:
                more = f" 等 {len(own)} 門" if len(own) > _PREMISE_LIST else ""
                out.append(f"{t} 本學期開的課：" + "、".join(_offered(o) for o in own[:_PREMISE_LIST]) + more)
    return "前提檢查：" + "。".join(out)


_GUESS_LIST = 8


def _teacher_guess_sentence(g) -> str:
    """王老師 / 周一騰老師 (P0 follow-up (4)): said to the student, not how the sentence was read
    (pF 2026/12/07: 老師名只有「騰」 came back in the reply as 只識別到騰字)."""
    if g is None:
        return ""
    if g.chosen:
        return f"以下是{g.chosen}老師的課（本學期姓「{g.fragment}」的老師只有這一位）"
    if not g.candidates:
        if len(g.written) > len(g.fragment):
            return f"本學期沒有找到「{g.written}」老師開的課，請學生確認老師的名字"
        return f"本學期沒有姓「{g.fragment}」的老師開課，請學生確認老師的名字"
    more = "等" if len(g.candidates) > _GUESS_LIST else ""
    return (f"本學期姓「{g.fragment}」的老師有 {'、'.join(g.candidates[:_GUESS_LIST])}{more}"
            f"（共 {len(g.candidates)} 位），請學生說是哪一位")


def _topic_line(t) -> str:
    """topic_unmatched (P0 follow-up (6)): the listed courses miss the topic; the catalogue has courses named with it."""
    if t is None:
        return ""
    words = "、".join(f"「{w}」" for w in t.terms)
    examples = "、".join(f"{n}（{tr or '時間未定'}）" for n, tr in t.examples)
    return (f"主題檢查：符合條件的課沒有一門課名或每週主題含{words}；不看條件時，課名含這些字的有 {t.count} 門"
            + (f"，例如 {examples}" if examples else ""))


def _pref_note(hit, plan, aspects: dict) -> str:
    if plan is None or not plan.prefs:
        return ""
    a = aspects.get(hit.course_id, {})
    vals = [f"{_ASPECT_ZH.get(x['aspect'], x['aspect'])} {a[x['aspect']]:g}/5" for x in plan.prefs
            if a.get(x["aspect"]) is not None]
    return f"偏好依據：{'、'.join(vals)}（加分 {hit.pref:+.2f}）" if vals else "偏好依據：沒有這些面向的資料"


def _low_flags(result, top_k: int) -> list[bool]:
    """Per listed hit, below the relevance threshold of its score (course_search.relevance)."""
    from course_search import relevance

    return [relevance.is_low(h, result.plan, relevance.THRESHOLDS) for h in result.hits[:top_k]]


def _evidence_line(h, c, result, engine, low: bool) -> str:
    """The 命中依據 line; a bug here drops the line, never the answer."""
    from course_search import relevance

    try:
        assessment = getattr(engine, "assessment", None)
        parts = relevance.evidence(h, c, assessment(h.course_id) if assessment else None, result.plan,
                                   list(getattr(result, "expansions", None) or []),
                                   relevance.by_named_teacher(getattr(result, "diag", None)))
        return relevance.card_line(parts, low)
    except Exception as e:  # noqa: BLE001
        # the type only: a message could carry the student's topic words
        logger.warning("evidence line skipped (bug, %s) for %s", type(e).__name__, h.course_id)
        return relevance.card_line([], low)


def format_v4(result, engine, top_k: int) -> str:
    """Lines in the legacy format. First line: the planner's reading; second: the reason codes
    (course_search.status); then, when they apply, the premise check and the condition counts. Under
    each course, indented: notes (restrictions, 大綱未註明), conditions met and broken, the
    preference basis; then the 命中依據 line, led by 低相關 when the course is below the relevance
    threshold (scores are never shown). Only the numbered course lines match parse_formatted_docs."""
    from course_search.status import status_line

    head = [_plan_line(result), status_line(result.codes or ["ok"])]
    premise = _premise_line(result.premise)
    if result.premise is None and result.notice:   # the check failed; keep what the search noticed
        premise = f"前提檢查：{result.notice}"
    guess = _teacher_guess_sentence(getattr(result, "teacher_guess", None))
    if guess:   # said first: the reply opens with whom 騰 was taken as
        premise = "前提檢查：" + guess + ("。" + premise.removeprefix("前提檢查：") if premise else "")
    head += [x for x in (premise, _condition_line(result), _topic_line(getattr(result, "topic", None))) if x]
    aspects = getattr(engine, "aspects", {}) or {}
    lows = _low_flags(result, top_k)
    lines = []
    for i, (h, low) in enumerate(zip(result.hits[:top_k], lows), 1):
        c = engine.course(h.course_id)
        if c is None:
            continue
        x = c.course
        lines.append(f"{i}. {x.name}｜course_id: {h.course_id}｜時間: {x.time_raw or '未定'}"
                     f"｜老師: {x.teacher or 'N/A'}｜學分: {x.point:g}")
        notes = _hit_notes(h)
        if h.matched:
            notes.append(f"符合：{_zh(h.matched)}")
        meta = getattr(c, "meta", {}) or {}
        kept = [k for k in h.violated if k.rpartition(":")[2] not in h.relaxed]   # skipped for a named course
        given_up = [k for k in h.violated if k.rpartition(":")[2] in h.relaxed]
        if kept:
            notes.append("未符合：" + "、".join(_violation(result.plan, k, meta) for k in kept))
        if given_up:
            notes.append("未符合（已放寬）：" + "、".join(_violation(result.plan, k, meta) for k in given_up))
        pref = _pref_note(h, result.plan, aspects)
        if pref:
            notes.append(pref)
        if notes:
            lines.append("  " + "；".join(notes))
        card = _evidence_line(h, c, result, engine, low)
        if card:
            lines.append(card)
    if not lines:
        return "\n".join(head + ["沒有可列出的課程，原因見檢索狀態與條件檢查。"])
    return "\n".join(head + lines) + _TIME_LEGEND


def _v4_retrieve(query: str, top_k: int, session_id: str, engine=None, planned=None) -> str:
    """One v5 search, formatted. engine: the main engine by default; planned: see CourseSearch.query."""
    from tools.session_profile import get_profile

    engine = engine if engine is not None else get_engine()
    result = engine.query(query, top_k, get_profile(session_id) if session_id else None, planned=planned)
    _log_scores(query, engine, result, top_k)
    return format_v4(result, engine, top_k)


# One line per search for finding out later why an answer went wrong: reason codes, what the ladder
# relaxed and the scores of the listed courses. The question only as a hash (observability rule).
# Not under tools.retrieve: that logger is the GPU/CPU routing, quiet below WARNING while it cools down.
SCORE_LOGGER = "retrieve_scores"
_score_logger = logging.getLogger(SCORE_LOGGER)


def _log_scores(query: str, engine, result, top_k: int) -> None:
    from course_search import relevance
    from observability.context import hash_text

    try:
        hits = result.hits[:top_k]
        diag = getattr(result, "diag", None)
        _score_logger.info("retrieve scores", extra={
            # the query retrieve_tool received (the agent's rewrite), not the student's message:
            # a different field from the request log's question_hash (p16 LOW-2)
            "query_hash": hash_text(query), "path": _path(engine),
            "reranked": any(h.rerank_prob is not None for h in hits),
            "threshold_version": relevance.THRESHOLDS.version,
            "codes": list(result.codes or ["ok"]),
            "relaxed": [name for name, _ in (diag.steps if diag else [])],
            "hits": relevance.score_record(hits, _low_flags(result, top_k)),
        })
    except Exception:  # noqa: BLE001 - the log line must never cost the student the answer
        _score_logger.exception("retrieve score log failed")


# ── v5-gpu -> v5-cpu fallback ───────────────────────────────────────────────────

# What the agent gets when neither engine can answer. The details go to the log only.
UNAVAILABLE = "ERROR: 課程檢索暫時無法使用，請稍後再試。"
# Failures of the GPU itself; the same search on the CPU can answer around them. RAM, model
# files and the database are shared by both engines, and a code bug would repeat, so the other
# kinds are not retried on the CPU.
GPU_KINDS = frozenset({"gpu_oom", "cuda"})
# Narrow on purpose: only torch's allocator messages count, not RuntimeError in general.
# CPU: c10's DefaultCPUAllocator ("not enough memory" / "can't allocate memory"). GPU: older torch
# raises CUDA errors as RuntimeError("CUDA error: ..."); newer ones as torch.AcceleratorError.
_CPU_ALLOC_MESSAGE = re.compile(r"DefaultCPUAllocator|can't allocate memory|not enough memory")
_GPU_MESSAGE = re.compile(r"CUDA|cuDNN|CUBLAS|cuBLAS|NCCL|out of memory")


def runtime_failure_kind(e: BaseException) -> str | None:
    """The kind of runtime failure (gpu_oom, cuda, memory, database, os), or None for a code bug.

    Runtime failures depend on the machine, not on the query or the code. Only GPU_KINDS move a
    request to the CPU engine; the kind is also what the log and /api/health report. Pass the
    original exception, not SearchFailed (see _unwrap).
    """
    from course_search.engine import ReleaseMismatch

    if isinstance(e, ReleaseMismatch):
        return None
    names = {c.__name__ for c in type(e).__mro__}
    if "OutOfMemoryError" in names:                  # torch.cuda.OutOfMemoryError
        return "gpu_oom"
    if isinstance(e, MemoryError) or (isinstance(e, RuntimeError) and _CPU_ALLOC_MESSAGE.search(str(e))):
        return "memory"
    if "AcceleratorError" in names or (isinstance(e, RuntimeError) and _GPU_MESSAGE.search(str(e))):
        return "cuda"
    import psycopg2

    if isinstance(e, (psycopg2.OperationalError, psycopg2.InterfaceError)):
        return "database"
    if isinstance(e, OSError):                       # model files, Hugging Face hub, sockets, timeouts
        return "os"
    return None


def _unwrap(e: BaseException):
    """(original exception, (plan, planner_error) or None). CourseSearch.query raises a failure after
    the planner as SearchFailed with the planner's reading attached and the original as __cause__."""
    from course_search.engine import SearchFailed

    if isinstance(e, SearchFailed) and e.__cause__ is not None:
        return e.__cause__, (e.plan, e.planner_error)
    return e, None


def _iso(t: float | None) -> str | None:
    from datetime import datetime

    return None if t is None else datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds")


class Cooldown:
    """After `after` runtime failures in a row, skip this engine for `seconds`; then let one
    request try it (the others keep skipping it for one more period while it does).

    _v4_cooldown guards the GPU engine (skipped: the CPU engine answers), _cpu_cooldown the CPU
    engine (skipped: unavailable), so a GPU that keeps running out of memory, or a CPU engine that
    cannot load, does not cost every request a failed attempt. seconds=0 turns this off. A success
    resets the count. Logs the start (in the caller's warning), the end and the recovery (info);
    skipped requests only at debug. clock drives the logic (monotonic); wall only stamps the times
    status() reports.
    """

    def __init__(self, after: int, seconds: float, clock=time.monotonic, wall=time.time, name: str = "v5-gpu"):
        self.after, self.seconds, self.clock, self.wall, self.name = after, seconds, clock, wall, name
        self.failures, self.until, self.until_wall, self.skipped = 0, 0.0, None, 0
        self.last_kind, self.last_failure_at = None, None
        self._lock = threading.Lock()

    def _tripped(self) -> bool:
        return self.seconds > 0 and self.failures >= self.after

    def acquire(self) -> bool:
        """True: try this engine. False: cooling down, skip it."""
        with self._lock:
            if not self._tripped():
                return True
            now = self.clock()
            if now < self.until:
                self.skipped += 1
                return False
            # Cooldown over. This caller probes; pushing `until` on keeps the others off meanwhile,
            # and if the probe ends without a verdict (a code bug), it is tried again one period later.
            logger.info("%s cooldown over after skipping it for %d requests; trying it", self.name, self.skipped)
            self.until, self.until_wall, self.skipped = now + self.seconds, self.wall() + self.seconds, 0
            return True

    def failed(self, kind: str) -> bool:
        """Count a runtime failure; True when this one starts a cooldown."""
        with self._lock:
            self.failures += 1
            self.last_kind, self.last_failure_at = kind, self.wall()
            if not self._tripped():
                return False
            self.until, self.until_wall, self.skipped = self.clock() + self.seconds, self.wall() + self.seconds, 0
            return True

    def state(self) -> str:
        """For the failure warning: failures=n/N, or that this failure started a cooldown."""
        return (f"cooldown started for {self.seconds:g}s" if self._tripped()
                else f"failures={self.failures}/{self.after}")

    def succeeded(self) -> None:
        with self._lock:
            if self.failures:
                logger.info("%s recovered after %d runtime failures", self.name, self.failures)
            self.failures, self.until, self.until_wall, self.skipped = 0, 0.0, None, 0

    def status(self) -> dict:
        """For /api/health: no question text and no exception message, only the kind and times."""
        with self._lock:
            cooling = self._tripped() and self.clock() < self.until
            return {"in_cooldown": cooling, "cooldown_until": _iso(self.until_wall) if cooling else None,
                    "failures": self.failures, "fallback_after": self.after, "cooldown_seconds": self.seconds,
                    "last_failure_kind": self.last_kind, "last_failure_at": _iso(self.last_failure_at)}


def _new_cooldown(name: str) -> Cooldown:
    from paths import V4_FALLBACK_AFTER, V4_FALLBACK_COOLDOWN

    return Cooldown(V4_FALLBACK_AFTER, V4_FALLBACK_COOLDOWN, name=name)


_v4_cooldown = _new_cooldown("v5-gpu")
_cpu_cooldown = _new_cooldown("v5-cpu")
_cpu_engine = None
_cpu_engine_lock = threading.Lock()
_served = {"v5-gpu": 0, "v5-cpu": 0, "unavailable": 0}
_last_fallback_at: float | None = None


def _cpu_mode() -> str:
    from paths import V4_CPU_FALLBACK

    return V4_CPU_FALLBACK


def _path(engine) -> str:
    return "v5-gpu" if engine.runtime.device == "cuda" else "v5-cpu"


def _has_cpu_tier(engine) -> bool:
    """A CPU engine behind the GPU one: only when the main engine is on the GPU and it is not off."""
    return engine is not None and engine.runtime.device == "cuda" and _cpu_mode() != "off"


def get_cpu_engine():
    """The CPU twin of the main engine (same release, float32, no reranking), loaded once."""
    global _cpu_engine
    if _cpu_engine is None:
        with _cpu_engine_lock:
            if _cpu_engine is None:
                t0 = time.monotonic()
                _cpu_engine = get_engine().cpu_twin()
                logger.info("v5-cpu engine loaded in %.1fs", time.monotonic() - t0)
    return _cpu_engine


def preload_fallback() -> None:
    """V4_CPU_FALLBACK=preload: load the CPU engine at startup, after the main one. A failure is
    logged and the engine is loaded on the first GPU failure instead; it never stops the app."""
    try:
        if _cpu_mode() == "preload" and _has_cpu_tier(get_engine()):
            get_cpu_engine()
    except Exception:  # noqa: BLE001 - the GPU engine still serves
        logger.exception("v5-cpu engine preload failed; it will be loaded on the first GPU failure")


def _answered(path: str, out: str) -> str:
    global _last_fallback_at
    _served[path] += 1
    if path != "v5-gpu":
        _last_fallback_at = time.time()
    logger.debug("retrieve path=%s", path)
    return out


def fallback_status() -> dict:
    """For /api/health. route: what the next request uses (v5-gpu, v5-cpu, unavailable)."""
    engine = _engine
    gpu, cpu = _v4_cooldown.status(), _cpu_cooldown.status()
    if engine is None:
        route = "unavailable"
    elif not _has_cpu_tier(engine) or not gpu["in_cooldown"]:
        route = _path(engine)
    else:
        route = "unavailable" if cpu["in_cooldown"] else "v5-cpu"
    return {"route": route, "primary": _path(engine) if engine is not None else None,
            "cpu_fallback": _cpu_mode(), "cpu_engine_loaded": _cpu_engine is not None,
            "gpu": gpu, "cpu": cpu, "served": dict(_served), "last_fallback_at": _iso(_last_fallback_at)}


def _log_failure(path: str, cause: BaseException, kind: str | None, then: str, state: str = "") -> None:
    if kind is None:                                 # a code bug: the traceback, not a warning
        logger.error("%s search failed (bug, %s); %s", path, type(cause).__name__, then, exc_info=cause)
        return
    hint = "; the CUDA context may stay broken until the app restarts" if kind == "cuda" else ""
    logger.warning("%s search failed (%s, %s: %s); %s%s%s", path, kind, type(cause).__name__,
                   str(cause)[:200], then, f"; {state}" if state else "", hint)


def _on_cpu(query: str, top_k: int, session_id: str, planned=None) -> str:
    """The CPU engine answers, or UNAVAILABLE."""
    if not _cpu_cooldown.acquire():
        logger.debug("v5-cpu cooling down too; unavailable")
        return _answered("unavailable", UNAVAILABLE)
    try:
        out = _v4_retrieve(query, top_k, session_id, get_cpu_engine(), planned)
    except Exception as e:
        cause, _ = _unwrap(e)
        kind = runtime_failure_kind(cause)
        if kind is not None:
            _cpu_cooldown.failed(kind)
        _log_failure("v5-cpu", cause, kind, "unavailable", _cpu_cooldown.state() if kind else "")
        return _answered("unavailable", UNAVAILABLE)
    _cpu_cooldown.succeeded()
    return _answered("v5-cpu", out)


def _session_of(config: RunnableConfig | None) -> str:
    return ((config or {}).get("configurable") or {}).get("thread_id") or ""


@tool("retrieve_tool")
def _retrieve_tool_v4(query: str, top_k: int = 10, config: RunnableConfig = None) -> str:
    """檢索符合學生需求的課程候選清單(查課與排課都用這個)。

    參數:
    - query: 學生的需求原句。時段、星期、學分、授課語言、通識類別、評量方式、系所、老師、課名與否定
      都留在句子裡,由工具解析,不要自己拆成關鍵字。要能單獨看懂:接續上文的追問要補成完整一句
      (前一句問機器學習、這句說那星期四的呢 → 傳 星期四的機器學習)。
    - top_k: 最多回傳幾門候選(查課用預設即可;排課建議 20)

    回傳:編號候選清單,每門含 **course_id(13 位)**、課名、時間、老師、學分。
    第一行是規劃器的解讀(主題、指名、偏好、意圖)。第二行是檢索狀態,逗號分隔的原因碼:
    ok、relaxed(條件放寬過)、no_candidates(沒有可列出的課)、named_teacher_missing(指名老師本學期沒課)、
    named_teacher_not_teaching(老師沒開指名的課)、named_course_missing、named_course_cancelled、
    named_teacher_guessed(學生只寫了姓,本學期姓這個的只有一位,當成這位)、named_teacher_unclear(老師找不到或同姓有好幾位,
    列出候選)、topic_unmatched(列出的課都沒對上主題)、out_of_scope、vague(句子太空泛)、
    planner_failed。
    有指名錯誤或老師名不完整時接一行「前提檢查」(老師本學期開的課、這門課的老師、名稱相近的課、被當成哪位
    老師或候選人);有放寬或沒有課時接一行「條件檢查」(符合全部條件幾門、各條件單獨幾門、依序放寬了什麼);
    topic_unmatched 時接一行「主題檢查」(不看條件時課名含主題字的課)。這幾行是回答開頭要告訴學生的事實。
    某門課下一行開頭空兩格的是註記:注意事項(限本系、必修灌檔、大綱未註明評分方式等)、符合與未符合的條件
    (未符合附要求的值與這門課的值)、偏好依據(評鑑面向分數)。注意事項要一併告訴學生。
    註記之後的「命中依據」說明這門課為什麼列出來(指名的課、課名含、每週主題有、大綱寫)。
    這裡只有小卡片;大綱、評分細節、每週主題要用 course_info_tool(course_ids, fields) 以課號查。
    要排課時,把這些 course_id 用逗號接起來傳給 schedule_tool。
    """
    session_id = _session_of(config)
    try:
        engine = get_engine()
    except Exception as e:  # noqa: BLE001 - the main engine could not load; nothing can answer
        _log_failure("v5", e, runtime_failure_kind(e), "unavailable")
        return _answered("unavailable", UNAVAILABLE)
    path, cpu_tier = _path(engine), _has_cpu_tier(engine)
    if cpu_tier and not _v4_cooldown.acquire():
        logger.debug("v5-gpu cooling down; v5-cpu")
        return _on_cpu(query, top_k, session_id)
    try:
        out = _v4_retrieve(query, top_k, session_id, engine)
    except Exception as e:
        cause, planned = _unwrap(e)
        kind = runtime_failure_kind(cause)
        if not (cpu_tier and kind in GPU_KINDS):
            _log_failure(path, cause, kind, "unavailable")
            return _answered("unavailable", UNAVAILABLE)
        _v4_cooldown.failed(kind)
        _log_failure(path, cause, kind, "answering with v5-cpu", _v4_cooldown.state())
        return _on_cpu(query, top_k, session_id, planned)
    if cpu_tier:
        _v4_cooldown.succeeded()
    return _answered(path, out)


# ── Tool ──────────────────────────────────────────────────────────────────────


@tool("retrieve_tool")
def _retrieve_tool_legacy(
    keyword: str,
    top_k: int = 10,
    sql_filter: str = "",
    config: RunnableConfig = None,
) -> str:
    """檢索符合條件的課程候選清單(查課與排課都用這個)。

    參數:
    - keyword: 想找的課程描述(如「人工智慧」「資料庫」)
    - top_k: 最多回傳幾門候選(查課用預設即可;排課建議 20)
    - sql_filter: 可選的篩選代號(text_to_sql_tool 的回傳值,形如 filter-3fa2c1b09d7e),
      原樣填入,用來過濾時段、課程類別等;沒有篩選條件就留空

    回傳:編號候選清單,每門含 **course_id(13 位)**、課名、時間、老師、學分。
    要排課時,把這些 course_id 用逗號接起來傳給 schedule_tool。
    使用者上傳過成績單時,修過或本學期已選的課會自動排除,並在清單後註明排除了哪些。
    """
    # session_id 由框架注入,LLM 看不到也填不了(同 my_schedule_tool)
    session_id = ((config or {}).get("configurable") or {}).get("thread_id")
    try:
        if sql_filter and sql_filter.startswith("ERROR:"):
            return f"ERROR: 時間過濾條件無效，請重新執行 text_to_sql_tool。原始錯誤: {sql_filter[len('ERROR:'):]}"
        # 只接受 text_to_sql_tool 發出的代號,不接受 SQL —— 見 text_to_sql.py 的 _FILTER_CACHE
        where, filter_params = "", {}
        if sql_filter.strip():
            resolved = resolve_filter(sql_filter)
            if resolved is None:
                return (
                    "ERROR: 時間過濾條件無效，請重新執行 text_to_sql_tool。"
                    "sql_filter 只接受 text_to_sql_tool 回傳的篩選代號,請原樣填入。"
                )
            where, filter_params = resolved
        if USE_SQLITE:
            # 已棄用的路徑不加新功能:這裡不排除已修課
            return _sqlite_retrieve(keyword, top_k, where)
        else:
            return _pg_retrieve(
                keyword, top_k, where, filter_params, taken=taken_courses_for(session_id)
            )
    except FileNotFoundError as e:
        return f"ERROR: 找不到檢索索引({e.filename or e})。{_MISSING_ARTIFACT_HINT}"
    except sqlite3.Error as e:
        return f"ERROR: 課程資料庫無法查詢({e})。請確認 data.db 已就緒。"
    except Exception as e:
        return f"ERROR: 檢索時發生錯誤:{e}"


retrieve_tool = _retrieve_tool_v4 if SEARCH_BACKEND == "v4" else _retrieve_tool_legacy
register_tool(retrieve_tool)


# ---- P0-6 回覆核對的證據來源:候選課的課號、時間、老師、學分(harness/grounding)----
# 前提檢查(P0-2,feat/retrieval-failure-reasons)那一行:「前提檢查：」後面是用「。」接起來的句子,
# 其中「王小明 本學期開的課：A（course_id X，二56）、B（course_id Y，時間未定）」列出老師本學期的課。
# 課號刻意不用「｜course_id:」欄位(不進候選課卡片),但模型可能把這些課寫進回覆的表格。
# - 一行可能有兩位老師各一句,所以逐句解析,課只算給同一句開頭的老師(pY 2026/12/06)。
# - 句子要在行首或「。」之後,老師名不含「：」「=」「｜」;規劃器解讀行會回顯使用者的字,整行跳過(pZ)。
_PREMISE_SENTENCE = re.compile(r"(?:^前提檢查：|^|。)(?P<teacher>[^。：:=｜\n]+?) 本學期開的課：(?P<items>[^。\n]*)")
_PREMISE_ITEM = re.compile(r"(?:^|[、：])(?P<name>[^、：]+?)（course_id (?P<id>\S+?)，(?P<time>[^）]*)）")
_PLANNER_LINE = "規劃器解讀"
_EVIDENCE_LINE = "命中依據"     # also repeats the student's topic words (PR-B)


def _premise_facts(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        if line.lstrip().startswith((_PLANNER_LINE, _EVIDENCE_LINE)):
            continue
        for sentence in _PREMISE_SENTENCE.finditer(line):
            teacher = sentence.group("teacher").strip()
            for item in _PREMISE_ITEM.finditer(sentence.group("items")):
                if is_course_id(item.group("id")):
                    out.append({"name": item.group("name").strip(), "course_id": item.group("id"),
                                "teacher": teacher, "time": item.group("time"), "credits": None, "rank": 9})
    return out


def _grounding_facts(text: str) -> list:
    from harness.grounding import CourseFact

    return [
        CourseFact(name=c["name"], course_id=c["course_id"], teacher=c["teacher"],
                   time=c["time"], credits=c["credits"], rank=c.get("rank", 0))
        for c in [*parse_formatted_docs(text), *_premise_facts(text)]
    ]


from harness.grounding import register_evidence_extractor  # noqa: E402 — 放在工具定義旁,格式改了一起看到

register_evidence_extractor(retrieve_tool.name, _grounding_facts)
