"""course_search/search_text.py must stay the same as CourseDataPrep's src/prep/struct/search_text.py.

    uv run python -m tests.test_cs_search_text

The stored e5 vectors and pg_search tokens are computed from doc_text and _char12 at build time;
the engine also refuses a release whose text hash differs (course_search.engine.check_release).
This test catches the drift earlier, when the sibling checkout is present.
"""
from pathlib import Path

from course_search.search_text import _char12
from tests._runner import run

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT.parent / "CourseDataPrep" / "src" / "prep" / "struct" / "search_text.py"


def test_same_as_course_data_prep():
    if not PREP.exists():
        return f"skipped: no CourseDataPrep checkout at {PREP.parent.parent.parent.parent}"
    ours = (ROOT / "course_search" / "search_text.py").read_text(encoding="utf-8")
    theirs = PREP.read_text(encoding="utf-8").replace("from prep.struct.catalog import", "from course_search.catalog import")
    assert ours == theirs, "course_search/search_text.py differs from CourseDataPrep src/prep/struct/search_text.py"
    return None


def test_char12_unigrams_bigrams_and_words():
    assert _char12("統計學 R語言") == ["統", "計", "學", "統計", "計學", "r", "語", "言", "語言"]


if __name__ == "__main__":
    run(globals())
