"""The pure parts of tests/_eval_relevance.py: labels, samples, threshold choice, bootstrap.

    uv run python -m tests.test_eval_relevance
"""
from tests._eval_relevance import (bootstrap, check_prefix, choose_threshold, flag_stats, judged_questions,
                                   load_labels, samples, stale_questions, unjudged)
from tests._runner import raises, run

GOLD = [{"qid": "r010", "ref": {"need": "機器學習"}}, {"qid": "r011", "ref": {"need": "機器學習"}},
        {"qid": "r000", "ref": {"need": "", "named_course": "藏語"}}]


def test_qrels_win_over_the_cache_and_the_cache_is_keyed_by_the_gold_need():
    cache = [("qwen3:14b", "umbrela-zh-v1", "機器學習", "1142000000001", 1),
             ("qwen3:14b", "umbrela-zh-v1", "機器學習", "1142000000002", -1),
             ("qwen3:14b", "other-version", "機器學習", "1142000000003", 3),
             ("gemma", "umbrela-zh-v1", "機器學習", "1142000000004", 3)]
    qrels = [{"qid": "r010", "course_id": "1142000000001", "grade": 3}]
    lab = load_labels(qrels, GOLD, cache)
    assert lab[("r010", "1142000000001")] == 3                 # qrels win
    assert lab[("r011", "1142000000001")] == 1                 # same need, from the cache
    assert lab[("r010", "1142000000002")] == 0                 # unparseable counts as 0
    assert ("r010", "1142000000003") not in lab and ("r010", "1142000000004") not in lab


def test_qrels_of_a_question_whose_need_changed_are_not_used():
    """r162's gold need changed after the qrels were made (11/29-30 reconciliation): its old grades
    judged another need, so the cache under the current need is used instead."""
    old_gold = [{"qid": "r010", "ref": {"need": "機器學習"}}, {"qid": "r011", "ref": {"need": "機器學習、統計"}}]
    qrels = [{"qid": "r010", "course_id": "a", "grade": 3}, {"qid": "r011", "course_id": "a", "grade": 0}]
    cache = [("qwen3:14b", "umbrela-zh-v1", "機器學習", "a", 2)]
    lab = load_labels(qrels, GOLD, cache, qrels_gold=old_gold)
    assert lab[("r010", "a")] == 3 and lab[("r011", "a")] == 2
    assert stale_questions(GOLD, old_gold) == {"r011"}


def test_only_questions_with_a_gold_topic_are_judged():
    assert judged_questions(GOLD) == {"r010", "r011"}


def _run(qid, path, hits, has_need=True, steps=()):
    return {"qid": qid, "path": path, "has_need": has_need, "steps": list(steps), "codes": ["ok"],
            "hits": [{"course_id": c, "rank": i, "dense_cos": d, "dense_rank": i, "rerank_prob": p,
                      "named_exact": n} for i, (c, d, p, n) in enumerate(hits)]}


def test_samples_leave_out_named_unlabeled_no_need_and_relaxed_apart():
    labels = {("r010", "a"): 3, ("r010", "b"): 0, ("r010", "c"): 1, ("r011", "a"): 2}
    runs = [_run("r010", "rerank", [("a", .9, .95, False), ("b", .5, .1, False), ("c", .4, None, False),
                                    ("x", .3, .2, False), ("n", .2, .2, True)]),
            _run("r011", "rerank", [("a", .9, .6, False)], steps=["weekday"]),
            _run("r012", "rerank", [("a", .9, .6, False)], has_need=False)]
    s = samples(runs, labels, "rerank", {"r010", "r011", "r012"})
    assert s["kept"] == {"r010": [(0.95, True), (0.1, False)]}
    assert s["relaxed"] == {"r011": [(0.6, True)]}
    assert s["skipped"] == {"no_need": 1, "named_exact": 1, "unlabeled": 1, "no_score": 1}
    d = samples(runs, labels, "dense", {"r010"})
    assert d["kept"] == {}                                          # the dense rows are separate


def test_threshold_is_the_largest_cut_meeting_the_precision():
    pairs = [(0.1, False), (0.2, False), (0.3, False), (0.4, True), (0.5, False), (0.8, True), (0.9, True)]
    t = choose_threshold(pairs, 0.75, 2)
    assert abs(t - 0.65) < 1e-9                                     # 4 of 5 below are not relevant
    st = flag_stats(pairs, t)
    assert (st["flagged"], st["correct"], st["recall"]) == (5, 4, 1.0)
    assert abs(choose_threshold(pairs, 0.99, 2) - 0.35) < 1e-9      # stricter: stop before the 0.4
    assert choose_threshold([(0.5, True)], 0.9, 1) is None


def test_bootstrap_is_reproducible():
    per_q = {f"q{i}": [(0.1 * i, i > 4)] for i in range(10)}
    a = bootstrap(per_q, 0.9, 1, n=50, seed=1)
    assert a == bootstrap(per_q, 0.9, 1, n=50, seed=1)
    assert a["lo"] <= a["median"] <= a["hi"]


def test_unjudged_lists_each_pair_once():
    runs = [_run("r010", "rerank", [("a", .9, .9, False), ("b", .1, .1, False)]),
            _run("r010", "dense", [("b", .1, None, False)]), _run("r000", "dense", [("z", .1, None, False)])]
    assert unjudged(runs, {("r010", "a"): 3}, {"r010"}) == [("r010", "b")]


def test_label_commands_require_the_qrels_gold():
    import sys

    from tests import _eval_relevance as E

    argv = sys.argv
    sys.argv = ["x", "score", "--runs", "r", "--gold", "g", "--qrels", "q", "--cache", "c", "--out", "o"]
    try:
        with raises(SystemExit):
            E.main_()
    finally:
        sys.argv = argv


def test_semester_lock():
    check_prefix(["1142000000001"], "1142")
    with raises(SystemExit, match="1151"):
        check_prefix(["1142000000001", "1151000000001"], "1142")


if __name__ == "__main__":
    run(globals())
