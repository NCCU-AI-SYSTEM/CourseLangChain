"""course_search.store: the course_struct schema loader's SQL dialect, vector parsing, refusal without it,
alias expansion.

    uv run python -m tests.test_cs_store

From scheduling_test v5.0（2dd2834） tests/test_v4_struct_pg.py and test_v4_struct_store.py, without
the tests that compare against a local course_struct.db (they stay in research).
"""
import numpy as np

from course_search.store import _pg_sql, _targets, _vector, expand_aliases, load_struct_pg
from tests._runner import raises, run

ALIASES = {"個經": ("個體經濟學",), "初會": ("初級會計學",), "五管": ("營運與供應鏈管理", "行銷管理"),
           "大英": ("大學英文",)}


def test_pg_sql_translates_sqlite_dialect():
    assert _pg_sql("SELECT a FROM t WHERE b = ? AND c IN (?,?)") == "SELECT a FROM t WHERE b = %s AND c IN (%s,%s)"
    assert _pg_sql("SELECT offering_id, * FROM channel ORDER BY offering_id, rowid") == (
        "SELECT offering_id, * FROM channel ORDER BY offering_id, ctid")


def test_vector_parses_pgvector_text():
    v = _vector("[0.5,-1,0.25]")
    assert v.dtype == np.float32 and v.tolist() == [0.5, -1.0, 0.25]


def test_load_struct_pg_refuses_a_database_without_course_struct():
    class Cur:
        def execute(self, *_a):
            pass

        def fetchone(self):
            return (None,)

        def close(self):
            pass

    class Conn:
        autocommit = False

        def cursor(self, **_k):
            return Cur()

        def close(self):
            pass

    import psycopg2

    orig = psycopg2.connect
    psycopg2.connect = lambda _dsn: Conn()
    try:
        with raises(FileNotFoundError, match="no course_struct schema.*prep.load_struct"):
            load_struct_pg("postgresql://unused")
    finally:
        psycopg2.connect = orig


def test_expand_aliases():
    assert expand_aliases("想修個經", ALIASES) == ("想修個經 個體經濟學", ["個體經濟學"])
    assert expand_aliases("擋修初會(一)", ALIASES)[1] == ["初級會計學"]
    assert expand_aliases("先修五管", ALIASES)[1] == ["營運與供應鏈管理", "行銷管理"]
    assert expand_aliases("個體經濟學哪班好", ALIASES) == ("個體經濟學哪班好", [])   # already written out
    assert expand_aliases("統計學", ALIASES) == ("統計學", [])


def test_targets():
    assert _targets('["學士3", "學士4"]') == {("學士", 3), ("學士", 4)}
    assert _targets(None) == frozenset()


if __name__ == "__main__":
    run(globals())
