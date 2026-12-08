"""Course search: planner + rules, e5 dense, Qwen3 reranker on GPU.

Ported from scheduling_test v5.0（2dd2834）: the query side of src/v4 and src/v5 (slots,
planner_open). The data side was moved to CourseDataPrep prep.struct from the same tag; the two
meet only in the release's course_struct schema, described by contract.yaml (embed_model,
embed_dim, bm25_tokens). Entry point: course_search.engine.CourseSearch.
"""

SOURCE = "scheduling_test v5.0（2dd2834）"
# The release's PostgreSQL schema (CourseDataPrep prep.load_struct). It is written into SQL text.
SCHEMA = "course_struct"
