"""Low relevance and the 命中依據 line of each course card (PR-B, 2026/12/07). Pure functions.

Low relevance is judged per course from the scores the search kept on the hit:
- reranked courses (the GPU path's rerank_k head) by the Qwen3-Reranker yes-probability;
- the rest (the CPU path, which does not rerank, and the GPU path past rerank_k) by the e5 cosine.
The two scores live on different scales, so each has its own threshold. Both are None for now and
nothing is marked low; the scores are still logged (docs/RELEVANCE_THRESHOLDS.md).

Not judged: a plan without a topic (a search by conditions alone has nothing to be relevant to)
and the named course's exact match (put first by its name, not by meaning).

The evidence line quotes only the query's own words and the fixed assessment labels of
course_search.assessment.FORMAT_KEYS, never syllabus text: weekly topics are teacher-written and
the full syllabus goes through course_info with its untrusted-data markers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from course_search.assessment import AssessmentProfile, _one as item_status
from course_search.pipeline import Hit, SearchDiag, _norm
from course_search.planner import Plan


@dataclass(frozen=True)
class Thresholds:
    rerank_prob: float | None   # GPU path: below this reranker probability -> low
    dense_cos: float | None     # CPU path and unreranked courses: below this e5 cosine -> low
    version: str                # logged with every query, so the log says which thresholds judged


# Not set (lead p8, 2026/12/07; docs/RELEVANCE_THRESHOLDS.md). R-set on 114-2, 58 questions, top 10:
# only 49 of 573 listed courses judged not relevant (qwen3:14b, same family as the reranker). For a
# flag precision of 0.9 the reranker cut is 0.0016 (11 courses flagged, recall 0.20; no qualifying cut
# in 403 of 1000 question bootstraps, else 0.0008-0.0032), in the probability tail where fp16 vs fp32
# was not measured. The e5 cosine has no cut even at precision 0.7 (medians 0.912 vs 0.885).
# Next: the distribution from the retrieve_scores log, or a whole-list judgment (e.g. top 3 all low).
THRESHOLDS = Thresholds(rerank_prob=None, dense_cos=None, version="unset")

LOW_WORD = "低相關"
_TERM_SPLIT = re.compile(r"[\s、，,／/;；]+")
_MIN_TERM = 2
_MAX_TERM = 24     # a longer run without a separator is a pasted sentence, not a topic word (p16 LOW-1)
_MAX_TERMS = 3
_UNMATCHED = "查詢的主題字"   # unmatched words are not echoed under every course (p16 LOW-1)


def need_terms(need: str) -> list[str]:
    """The planner's topic split into the words shown back to the student."""
    terms = [t for t in _TERM_SPLIT.split(need or "") if _MIN_TERM <= len(t) <= _MAX_TERM]
    return list(dict.fromkeys(terms))[:_MAX_TERMS]


def is_low(hit: Hit, plan: Plan, th: Thresholds = THRESHOLDS) -> bool:
    if not plan.need or hit.named_exact:
        return False
    if hit.rerank_prob is not None:
        return th.rerank_prob is not None and hit.rerank_prob < th.rerank_prob
    if hit.dense_cos is not None:
        return th.dense_cos is not None and hit.dense_cos < th.dense_cos
    return False


def by_named_teacher(diag: SearchDiag | None) -> bool:
    """Every hit passed the named-teacher filter."""
    return diag is not None and any(name == "named_teacher" for name, _ in diag.hard)


def _key(s: str) -> str:
    return _norm(s).casefold()


def _topic_hits(course, terms: list[str], expansions: list[str]) -> tuple[list[str], list[str]]:
    """(words in the course name, words in its weekly topics). Alias expansions (from reviews and
    seeds) count only inside the course name; weekly topics are matched by the query's own words."""
    name = _key(course.course.name)
    topics = [_key(t) for t in (getattr(course, "topics", None) or []) if t]
    in_name = [t for t in dict.fromkeys(terms + [e for e in expansions if e]) if _key(t) and _key(t) in name]
    in_topics = [t for t in terms if t not in in_name and _key(t) and any(_key(t) in x for x in topics)]
    return in_name, in_topics


def on_topic(course, plan: Plan, expansions: list[str]) -> bool:
    """The course name or a weekly topic has a topic word: the same test as the 命中依據 line."""
    terms = need_terms(plan.need)
    return bool(terms) and any(_topic_hits(course, terms, expansions))


def topic_in_name(course, plan: Plan, expansions: list[str]) -> bool:
    """The course name has a topic word or an alias of it (not just a weekly topic)."""
    terms = need_terms(plan.need)
    return bool(terms) and bool(_topic_hits(course, terms, expansions)[0])


def _topic_parts(hit: Hit, course, plan: Plan, expansions: list[str]) -> list[str]:
    """Where the topic shows. Only words found in the course are shown; the student's other words are
    not repeated per course."""
    terms = need_terms(plan.need)
    if not terms:
        return []
    in_name, in_topics = _topic_hits(course, terms, expansions)
    topics = getattr(course, "topics", None) or []
    parts = []
    if in_name:
        parts.append("課名含 " + "、".join(in_name))
    if in_topics:
        parts.append("每週主題有 " + "、".join(in_topics))
    if not parts:
        where = "課名與每週主題沒有" if topics else "課名沒有"
        tail = "" if topics else "，大綱沒有列每週主題"
        tail += "，只是語意相近" if hit.dense_cos is not None else ""
        parts.append(f"{where}{_UNMATCHED}{tail}")
    return parts


def _assessment_part(assess: AssessmentProfile | None, plan: Plan) -> str:
    if assess is None or not (plan.assess_must or plan.assess_not):
        return ""
    has = [i for i in plan.assess_must if item_status(i, assess) == "yes"]
    lacks = [i for i in plan.assess_not if item_status(i, assess) == "no"]
    if has:
        return "大綱寫：" + "、".join(has) + ("，未列" + "、".join(lacks) if lacks else "")
    return "大綱未列" + "、".join(lacks) if lacks else ""


def evidence(hit: Hit, course, assess: AssessmentProfile | None, plan: Plan, expansions: list[str],
             named_teacher: bool) -> list[str]:
    """Why this course is on the list, from data already in hand. Empty when nothing applies."""
    parts = []
    if hit.named_exact:
        parts.append("指名的課")
    if named_teacher:
        parts.append("指名老師的課")
    parts += _topic_parts(hit, course, plan, expansions)
    a = _assessment_part(assess, plan)
    if a:
        parts.append(a)
    return parts


def card_line(parts: list[str], low: bool) -> str:
    if not parts and not low:
        return ""
    return "  命中依據：" + "；".join(([LOW_WORD] if low else []) + parts)


def score_record(hits: list[Hit], lows: list[bool]) -> list[dict]:
    """Per hit, for the log: the course id, the scores and two flags. Nothing from the query."""
    def r(x):
        return round(x, 3) if x is not None else None

    return [{"course_id": h.course_id, "dense_cos": r(h.dense_cos), "rerank_prob": r(h.rerank_prob),
             "named": h.named_exact, "low": low} for h, low in zip(hits, lows)]
