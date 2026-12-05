"""course_search.engine: the release check that refuses to serve mismatched vectors or texts.

    uv run python -m tests.test_cs_engine
"""
from types import SimpleNamespace

from course_search.engine import ReleaseMismatch, check_release, text_hash
from tests._runner import raises, run

HF = "intfloat/multilingual-e5-large-instruct"
TEXTS = ["課名: 自然語言處理", "課名: 大學英文"]


def _bundle(**meta):
    return SimpleNamespace(meta=meta)


def test_text_hash_matches_course_data_prep():
    # value computed by CourseDataPrep prep.v4.build_runtime.text_hash on the same texts
    assert text_hash(TEXTS) == text_hash(list(TEXTS)) and len(text_hash(TEXTS)) == 16
    assert text_hash(TEXTS) != text_hash(TEXTS[::-1])          # order matters: it is the vector order
    import hashlib
    h = hashlib.sha256()
    for t in TEXTS:
        h.update(t.encode("utf-8", "replace"))
    assert text_hash(TEXTS) == h.hexdigest()[:16]


def test_check_release_accepts_a_matching_release():
    b = _bundle(**{"embedding_hf_id:e5-large-instruct": HF, "embedding_text_hash:e5-large-instruct": text_hash(TEXTS)})
    check_release(b, "e5-large-instruct", HF, TEXTS)


def test_check_release_refuses_another_model_or_text():
    b = _bundle(**{"embedding_hf_id:e5-large-instruct": "BAAI/bge-m3",
                   "embedding_text_hash:e5-large-instruct": text_hash(TEXTS)})
    with raises(ReleaseMismatch, match="v4_embed_model"):
        check_release(b, "e5-large-instruct", HF, TEXTS)
    b = _bundle(**{"embedding_hf_id:e5-large-instruct": HF, "embedding_text_hash:e5-large-instruct": "0" * 16})
    with raises(ReleaseMismatch, match="not the one the vectors"):
        check_release(b, "e5-large-instruct", HF, TEXTS)


if __name__ == "__main__":
    run(globals())
