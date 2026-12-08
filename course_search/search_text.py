"""What the course search indexes per course: the document text and its character n-grams.

From scheduling_test v5.0（2dd2834）: doc_text from src/v4/pipeline.py, _char12 from
src/retrievers/sparse.py. The embedding and the pg_search tokens are computed from this
text, so the query side (CourseLangChain) must keep the same functions; contract.yaml's
bm25_tokens (char12) names the tokenizer.
"""

from __future__ import annotations

import re

from course_search.catalog import CatalogCourse

_HAN = re.compile(r"[一-鿿]")


def doc_text(c: CatalogCourse) -> str:
    x = c.course
    lines = [f"課名: {x.name}" + (f"（{x.name_en}）" if x.name_en else ""), f"教師: {x.teacher}",
             f"開課單位: {x.unit}　類別: {'、'.join(sorted(c.categories))}　語言: {x.lang}"]
    if x.objective:
        lines.append(f"課程目標: {x.objective.strip()[:600]}")
    if c.topics:
        lines.append(f"週次主題: {'、'.join(c.topics)[:500]}")
    if x.syllabus and len(x.objective or "") < 200:
        lines.append(f"課程簡介: {x.syllabus.strip()[:400]}")
    return "\n".join(lines)


def _char12(text: str) -> list[str]:
    out: list[str] = []
    for run in re.findall(r"[一-鿿]+|[A-Za-z0-9]+", text):
        if _HAN.match(run):
            out.extend(run)
            out.extend(run[i:i + 2] for i in range(len(run) - 1))
        else:
            out.append(run.lower())
    return out
