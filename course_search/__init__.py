"""Course search, v5 setting (SEARCH_BACKEND=v4): planner + rules, e5 dense, Qwen3 reranker on GPU.

Ported from scheduling_test v5.0（2dd2834）: the query side of src/v4 and src/v5 (slots,
planner_open). The data side was moved to CourseDataPrep prep.v4 from the same tag; the two
meet only in the release's v4 schema, described by contract.yaml (v4_embed_model,
v4_embed_dim, v4_bm25_tokens). Entry point: course_search.engine.CourseSearch.
"""

SOURCE = "scheduling_test v5.0（2dd2834）"
