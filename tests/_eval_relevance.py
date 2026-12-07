"""Setting the low-relevance thresholds of course_search.relevance (PR-B). Not a unit test: `run`
needs a loaded release, the e5 encoder and the reranker; the leading underscore keeps it out of
test runs. The pure parts (labels, threshold choice, bootstrap) are tested in test_eval_relevance.

    # B1 (114-2 release, CONTRACT_PATH pointing at that release's contract.yaml): both paths at once,
    # the reranking engine (SEARCH_DEVICE=cpu SEARCH_RERANK=on, fp32) and its CPU twin (no reranking)
    python -m tests._eval_relevance run --plans plans.pkl --qids-from r_qrels.jsonl --prefix 1142 --out runs_1142.jsonl
    # B2: list the unjudged (need, course) pairs; scheduling_test's src.eval.judge grades them
    # (same prompt, same cache key), run from a scheduling_test checkout
    python -m tests._eval_relevance todo --runs runs_1142.jsonl --gold r_gold.jsonl --qrels r_qrels.jsonl \\
        --qrels-gold r_gold_1102.jsonl --cache judge_cache.db --max 300 --out todo.jsonl
    # thresholds and the report
    python -m tests._eval_relevance score --runs runs_1142.jsonl --gold r_gold.jsonl --qrels r_qrels.jsonl \\
        --qrels-gold r_gold_1102.jsonl --cache judge_cache.db --out thresholds.json
    # B3 (115-1 release): the failure questions, read against the thresholds
    python -m tests._eval_relevance run --plans plans.pkl --qids-from r_fail_1151.jsonl --prefix 1151 --out runs_1151.jsonl
    python -m tests._eval_relevance fail --runs runs_1151.jsonl --thresholds thresholds.json

Definitions (standard names):
- label: the judge grade of (the gold need, course) on the 0-3 UMBRELA scale (Upadhyay et al., 2024),
  from r_qrels first, else the judge cache (qwen3:14b, umbrela-zh-v1); relevant = grade >= 2.
  Unparseable grades (-1) count as 0, as in scheduling_test.
- sample: one listed course (top 10) of one question. Left out: questions whose plan has no topic,
  the named course's exact match, and questions the ladder relaxed (reported apart).
- flagged at t: score < t. Precision of the flag = share of flagged courses that are not relevant;
  recall = share of the not-relevant courses that are flagged. The threshold is the largest t whose
  precision is at least --target (0.9) with at least --min-flagged flagged courses.
- rerank path: reranked courses by rerank_prob. dense path (the CPU twin): every course by dense_cos.
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from pathlib import Path

JUDGE_MODEL = "qwen3:14b"
JUDGE_VERSION = "umbrela-zh-v1"
RELEVANT = 2
PATHS = ("rerank", "dense")


def _jsonl(path: str) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


# ── run (needs the release) ──────────────────────────────────────────────


def _hit_row(rank: int, h) -> dict:
    return {"course_id": h.course_id, "rank": rank, "dense_cos": h.dense_cos, "dense_rank": h.dense_rank,
            "rerank_prob": h.rerank_prob, "named_exact": h.named_exact}


def check_prefix(course_ids: list[str], prefix: str) -> None:
    """Semester lock: a 114-2 run lists 1142… courses only, a 115-1 run 1151… only."""
    wrong = [c for c in course_ids if not c.startswith(prefix)]
    if wrong:
        raise SystemExit(f"semester lock: {len(wrong)} course ids do not start with {prefix}: {wrong[:3]}")


def cmd_run(a) -> None:
    import pickle

    from tools.retrieve import format_results, get_engine

    eng = get_engine()
    engines = {"rerank": eng, "dense": eng.cpu_twin()}
    if not eng.runtime.rerank:
        raise SystemExit("the main engine does not rerank: set SEARCH_RERANK=on")
    wanted = {r["qid"] for r in _jsonl(a.qids_from)}
    plans = pickle.loads(Path(a.plans).read_bytes())
    part = Path(a.out + ".part")
    with part.open("w", encoding="utf-8") as f:
        for qid, (query, planned) in plans.items():
            if qid not in wanted:
                continue
            for path, e in engines.items():
                r = e.query(query, 10, None, planned=planned)
                ids = [h.course_id for h in r.hits]
                check_prefix(ids, a.prefix)
                f.write(json.dumps({
                    "qid": qid, "path": path, "has_need": bool(r.plan.need), "codes": r.codes,
                    "steps": [s for s, _ in r.diag.steps] if r.diag else [],
                    "hits": [_hit_row(i, h) for i, h in enumerate(r.hits[:10])],
                    "text": format_results(r, e, 10)}, ensure_ascii=False) + "\n")
            print(qid, flush=True)
    part.rename(a.out)          # only a run that passed the semester lock throughout


# ── labels ───────────────────────────────────────────────────────────────


def _needs(gold: list[dict]) -> dict[str, str]:
    return {g["qid"]: (g.get("ref") or {}).get("need", "").strip() for g in gold}


def stale_questions(gold: list[dict], qrels_gold: list[dict]) -> set[str]:
    """Questions whose gold need differs from the one the qrels were judged against."""
    now, then = _needs(gold), _needs(qrels_gold)
    return {q for q in now if q in then and now[q] != then[q]}


def load_labels(qrels: list[dict], gold: list[dict], cache_rows: list[tuple],
                qrels_gold: list[dict] | None = None) -> dict[tuple, int]:
    """(qid, course_id) -> grade. qrels win, except for questions whose need changed since they were
    made (qrels_gold: the gold file they were judged against); the cache is keyed by the gold need."""
    need = _needs(gold)
    stale = stale_questions(gold, qrels_gold) if qrels_gold is not None else set()
    by_need: dict[str, list[str]] = {}
    for qid, n in need.items():
        if n:
            by_need.setdefault(n, []).append(qid)
    out: dict[tuple, int] = {}
    for model, version, n, cid, grade in cache_rows:
        if model == JUDGE_MODEL and version == JUDGE_VERSION:
            for qid in by_need.get(n, []):
                out[(qid, cid)] = max(int(grade), 0)
    for q in qrels:
        if q["qid"] not in stale:
            out[(q["qid"], q["course_id"])] = max(int(q["grade"]), 0)
    return out


def _cache_rows(path: str) -> list[tuple]:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return con.execute("SELECT model, version, need, course_id, grade FROM judge").fetchall()
    finally:
        con.close()


def _labels(a) -> dict[tuple, int]:
    qrels_gold = _jsonl(a.qrels_gold)
    print("qrels not used (need changed):", sorted(stale_questions(_jsonl(a.gold), qrels_gold)))
    return load_labels(_jsonl(a.qrels), _jsonl(a.gold), _cache_rows(a.cache), qrels_gold)


def judged_questions(gold: list[dict]) -> set[str]:
    return {g["qid"] for g in gold if (g.get("ref") or {}).get("need", "").strip()}


def unjudged(runs: list[dict], labels: dict[tuple, int], qids: set[str]) -> list[tuple]:
    return sorted({(r["qid"], h["course_id"]) for r in runs if r["qid"] in qids for h in r["hits"]
                   if (r["qid"], h["course_id"]) not in labels})


def cmd_todo(a) -> None:
    gold = _jsonl(a.gold)
    todo = unjudged(_jsonl(a.runs), _labels(a), judged_questions(gold))
    print(f"unjudged pairs: {len(todo)}")
    if len(todo) > a.max:
        print(f"more than {a.max}: stop and report")
        sys.exit(3)
    need = _needs(gold)
    with Path(a.out).open("w", encoding="utf-8") as f:
        for qid, cid in todo:
            f.write(json.dumps({"qid": qid, "need": need[qid], "course_id": cid}, ensure_ascii=False) + "\n")


# ── samples and thresholds ───────────────────────────────────────────────


def samples(runs: list[dict], labels: dict[tuple, int], path: str, qids: set[str]) -> dict:
    """Per question, (score, relevant) of each listed course; relaxed questions and unlabeled
    courses apart."""
    key = "rerank_prob" if path == "rerank" else "dense_cos"
    kept: dict[str, list[tuple[float, bool]]] = {}
    relaxed: dict[str, list[tuple[float, bool]]] = {}
    skipped = {"no_need": 0, "named_exact": 0, "unlabeled": 0, "no_score": 0}
    for r in runs:
        if r["path"] != path or r["qid"] not in qids:
            continue
        if not r["has_need"]:
            skipped["no_need"] += 1
            continue
        for h in r["hits"]:
            if h["named_exact"]:
                skipped["named_exact"] += 1
                continue
            g = labels.get((r["qid"], h["course_id"]))
            if g is None:
                skipped["unlabeled"] += 1
                continue
            s = h[key]
            if s is None:
                skipped["no_score"] += 1
                continue
            (relaxed if r["steps"] else kept).setdefault(r["qid"], []).append((float(s), g >= RELEVANT))
    return {"kept": kept, "relaxed": relaxed, "skipped": skipped}


def flag_stats(pairs: list[tuple[float, bool]], t: float) -> dict:
    flagged = [rel for s, rel in pairs if s < t]
    nonrel = sum(1 for _, rel in pairs if not rel)
    hit = sum(1 for rel in flagged if not rel)
    return {"flagged": len(flagged), "correct": hit, "nonrel": nonrel,
            "precision": hit / len(flagged) if flagged else None,
            "recall": hit / nonrel if nonrel else None}


def choose_threshold(pairs: list[tuple[float, bool]], target: float, min_flagged: int) -> float | None:
    """The largest cut whose flag precision reaches target. Cuts sit halfway between neighbouring
    scores, so the chosen value does not coincide with any sample's score."""
    scores = sorted({s for s, _ in pairs})
    cuts = [(x + y) / 2 for x, y in zip(scores, scores[1:])] + ([scores[-1] + 1e-6] if scores else [])
    best = None
    for t in cuts:
        st = flag_stats(pairs, t)
        if st["flagged"] >= min_flagged and st["precision"] is not None and st["precision"] >= target:
            best = t
    return best


def bootstrap(per_q: dict[str, list[tuple[float, bool]]], target: float, min_flagged: int,
              n: int = 1000, seed: int = 0) -> dict:
    """Resample questions with replacement; the spread of the chosen threshold."""
    rng = random.Random(seed)
    qids = sorted(per_q)
    ts, none = [], 0
    for _ in range(n):
        pick = [rng.choice(qids) for _ in qids]
        t = choose_threshold([p for q in pick for p in per_q[q]], target, min_flagged)
        if t is None:
            none += 1
        else:
            ts.append(t)
    ts.sort()
    if not ts:
        return {"n": n, "none": none, "lo": None, "hi": None, "median": None}
    return {"n": n, "none": none, "lo": ts[int(0.025 * (len(ts) - 1))], "hi": ts[int(0.975 * (len(ts) - 1))],
            "median": ts[len(ts) // 2]}


def deciles(pairs: list[tuple[float, bool]]) -> dict:
    out = {}
    for name, rel in (("relevant", True), ("not_relevant", False)):
        xs = sorted(s for s, r in pairs if r == rel)
        out[name] = {"n": len(xs), "q": [round(xs[int(p * (len(xs) - 1))], 3) for p in
                                         (0, .1, .25, .5, .75, .9, 1)] if xs else []}
    return out


def _sha256(path: str) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cmd_score(a) -> None:
    from tests._eval_failure_codes import wilson

    runs, labels = _jsonl(a.runs), _labels(a)
    qids = judged_questions(_jsonl(a.gold))
    report = {"qrels": a.qrels, "qrels_sha256": _sha256(a.qrels), "qrels_gold": a.qrels_gold,
              "qrels_gold_sha256": _sha256(a.qrels_gold), "gold_sha256": _sha256(a.gold),
              "cache": a.cache, "cache_sha256": _sha256(a.cache),
              "stale_qrels": sorted(stale_questions(_jsonl(a.gold), _jsonl(a.qrels_gold))),
              "target": a.target, "min_flagged": a.min_flagged, "paths": {}}
    for path in PATHS:
        s = samples(runs, labels, path, qids)
        pairs = [p for v in s["kept"].values() for p in v]
        t = choose_threshold(pairs, a.target, a.min_flagged)
        st = flag_stats(pairs, t) if t is not None else None
        rel_pairs = [p for v in s["relaxed"].values() for p in v]
        report["paths"][path] = {
            "questions": len(s["kept"]), "samples": len(pairs), "skipped": s["skipped"],
            "threshold": t, "stats": st,          # full float: rounding could move the cut past a sample
            # courses of one question are correlated: the question bootstrap is the main interval
            "precision_wilson_per_course": wilson(st["correct"], st["flagged"]) if st else None,
            "questions_with_a_flag": sum(1 for v in s["kept"].values() if t is not None and any(x < t for x, _ in v)),
            "bootstrap": bootstrap(s["kept"], a.target, a.min_flagged, a.boot),
            "deciles": deciles(pairs),
            "relaxed": {"questions": len(s["relaxed"]), "samples": len(rel_pairs), "deciles": deciles(rel_pairs),
                        "stats_at_threshold": flag_stats(rel_pairs, t) if t is not None else None},
        }
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({p: {k: v[k] for k in ("threshold", "stats", "bootstrap")} for p, v in report["paths"].items()},
                     ensure_ascii=False, indent=1))


def cmd_fail(a) -> None:
    """B3: how many listed courses each failure question gets flagged, per path. No labels."""
    th = json.loads(Path(a.thresholds).read_text(encoding="utf-8"))["paths"]
    for r in _jsonl(a.runs):
        key = "rerank_prob" if r["path"] == "rerank" else "dense_cos"
        t = th[r["path"]]["threshold"]
        scored = [h for h in r["hits"] if h[key] is not None and not h["named_exact"]]
        low = sum(1 for h in scored if t is not None and h[key] < t) if r["has_need"] else 0
        print(f"{r['qid']}\t{r['path']}\tneed={int(r['has_need'])}\tcodes={','.join(r['codes'])}\t"
              f"steps={','.join(r['steps']) or '-'}\tlow={low}/{len(r['hits'])}")


def main_() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--plans", required=True)
    p.add_argument("--qids-from", required=True, help="a jsonl with a qid field: which plans to run")
    p.add_argument("--prefix", required=True, help="semester lock: 1142 or 1151")
    p.add_argument("--out", required=True)
    for name in ("todo", "score"):
        p = sub.add_parser(name)
        p.add_argument("--runs", required=True)
        p.add_argument("--gold", required=True)
        p.add_argument("--qrels", required=True)
        p.add_argument("--cache", required=True)
        p.add_argument("--qrels-gold", required=True,
                       help="the gold file the qrels were judged against (r162's need changed since)")
        if name == "todo":
            p.add_argument("--max", type=int, default=300)
            p.add_argument("--out", required=True)
        else:
            p.add_argument("--target", type=float, default=0.9)
            p.add_argument("--min-flagged", type=int, default=5)
            p.add_argument("--boot", type=int, default=1000)
            p.add_argument("--out", required=True)
    p = sub.add_parser("fail")
    p.add_argument("--runs", required=True)
    p.add_argument("--thresholds", required=True)
    a = ap.parse_args()
    {"run": cmd_run, "todo": cmd_todo, "score": cmd_score, "fail": cmd_fail}[a.cmd](a)


if __name__ == "__main__":
    main_()
