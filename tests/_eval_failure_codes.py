"""Acceptance runs for P0-1 to P0-3 against a loaded release. Not a unit test (needs the database,
the planner and, for `brain`, the Brain Agent model); the leading underscore keeps it out of test runs.

    # H3: plan every question once, so main and this branch search the same plans
    python -m tests._eval_failure_codes plan  --questions r_fail_1151.jsonl r_gold.jsonl --out plans.pkl
    # H3 / H4: search with the cached plans (no planner call); run once on main, once on this branch
    python -m tests._eval_failure_codes run   --plans plans.pkl --out results.jsonl
    # H5: metrics; --base adds the main-vs-branch top-10 comparison
    python -m tests._eval_failure_codes score --questions r_fail_1151.jsonl r_gold.jsonl --results results.jsonl \\
        [--base results_main.jsonl]
    # H6: Brain Agent replies, for reading against expect_reply
    python -m tests._eval_failure_codes brain --questions r_fail_1151.jsonl --out replies.jsonl [--qids f000,f101]

Metrics (standard names; the hit definition is given with each):
- code accuracy per class: a question counts when every expect_codes code is in the status line and no
  forbid_codes code is; with its 95% Wilson interval. baseline_only questions are reported apart.
- first-relaxed accuracy (over-constrained): the first ladder step is gold_first_relaxed.
- Hit@5 (over-constrained with gold_exact_ids): a hit when at least one of the first 5 courses is in
  gold_exact_ids.
- vague false-positive rate (R-set): vague on an R-set question whose gold has a topic, a name, a
  condition or a preference.
- out_of_scope recall (R-set): out_of_scope among the R-set questions whose gold intents include
  out_of_scope or unsupported.
named_* codes are not scored on the R-set: its names are 114-2 teachers and courses, many of which are
not offered in 115-1, so the codes are right there and say nothing about false positives.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from pathlib import Path


def _questions(paths: list[str]) -> list[dict]:
    out = []
    for p in paths:
        out += [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def cmd_plan(a) -> None:
    from tools.retrieve import get_engine

    eng = get_engine()
    plans = {}
    for q in _questions(a.questions):
        t = time.monotonic()
        plans[q["qid"]] = (q["query"], eng.plan(q["query"]))
        print(f"{q['qid']} {time.monotonic() - t:.1f}s", flush=True)
    Path(a.out).write_bytes(pickle.dumps(plans))


def cmd_run(a) -> None:
    from tools.retrieve import format_results, get_engine

    eng = get_engine()
    plans = pickle.loads(Path(a.plans).read_bytes())
    with Path(a.out).open("w", encoding="utf-8") as f:
        for qid, (query, planned) in plans.items():
            r = eng.query(query, 10, None, planned=planned)
            diag = getattr(r, "diag", None)
            f.write(json.dumps({
                "qid": qid, "codes": getattr(r, "codes", []), "ids": [h.course_id for h in r.hits],
                "violated": [getattr(h, "violated", []) for h in r.hits],
                "steps": [list(s) for s in diag.steps] if diag else [],
                "text": format_results(r, eng, 10)}, ensure_ascii=False) + "\n")


def _ok(q: dict, codes: list[str]) -> bool:
    return set(q.get("expect_codes", [])) <= set(codes) and not set(q.get("forbid_codes", [])) & set(codes)


def cmd_score(a) -> None:
    qs = {q["qid"]: q for q in _questions(a.questions)}
    res = {r["qid"]: r for r in _questions([a.results])}
    report: dict = {}
    fail = [q for q in qs.values() if "cls" in q]
    for cls in ("premise", "overcon", "vague"):
        rows = [q for q in fail if q["cls"] == cls and not q.get("baseline_only") and q["qid"] in res]
        k = sum(_ok(q, res[q["qid"]]["codes"]) for q in rows)
        report[f"code_accuracy.{cls}"] = {"k": k, "n": len(rows), "ci95": wilson(k, len(rows)),
                                          "misses": [q["qid"] for q in rows if not _ok(q, res[q["qid"]]["codes"])]}
    base = [q for q in fail if q.get("baseline_only") and q["qid"] in res]
    report["baseline_only"] = {"k": sum(_ok(q, res[q["qid"]]["codes"]) for q in base), "n": len(base)}
    oc = [q for q in fail if q["cls"] == "overcon" and q["qid"] in res]
    first = [q for q in oc if q.get("gold_first_relaxed")]
    report["first_relaxed_accuracy"] = {
        "k": sum(bool(res[q["qid"]]["steps"]) and res[q["qid"]]["steps"][0][0] == q["gold_first_relaxed"] for q in first),
        "n": len(first)}
    hit = [q for q in oc if q.get("gold_exact_ids")]
    report["hit@5_exact"] = {"k": sum(bool(set(res[q["qid"]]["ids"][:5]) & set(q["gold_exact_ids"])) for q in hit),
                             "n": len(hit)}
    rset = [q for q in qs.values() if "ref" in q and q["qid"] in res]
    specific = [q for q in rset if any(q["ref"].get(k) for k in ("need", "named_course", "named_teacher", "must",
                                                                  "must_not", "prefs"))]
    fp = [q["qid"] for q in specific if "vague" in res[q["qid"]]["codes"]]
    report["rset_vague_false_positive"] = {"k": len(fp), "n": len(specific), "qids": fp}
    oos = [q for q in rset if {"out_of_scope", "unsupported"} & set(q["ref"].get("intents", []))]
    report["rset_out_of_scope_recall"] = {"k": sum("out_of_scope" in res[q["qid"]]["codes"] for q in oos),
                                          "n": len(oos)}
    if a.base:
        b = {r["qid"]: r for r in _questions([a.base])}
        ok_same = [qid for qid, r in res.items() if r["codes"] == ["ok"] and qid in b]
        diff = [qid for qid in ok_same if r_ids(res, qid) != r_ids(b, qid)]
        changed = [qid for qid, r in res.items() if r["codes"] != ["ok"] and qid in b and r_ids(res, qid) != r_ids(b, qid)]
        report["top10_vs_main"] = {"ok_questions": len(ok_same), "ok_but_different": diff,
                                   "coded_and_different": changed}
    print(json.dumps(report, ensure_ascii=False, indent=1))


def r_ids(res: dict, qid: str) -> list[str]:
    return res[qid]["ids"][:10]


def _tool_outputs(g, thread_id: str) -> list[dict]:
    """The tool messages of one turn, read back from the agent's checkpointer: the reply is judged
    against what the tool actually returned (r009, 2026/12/06: 10 courses returned, 抱歉 answered)."""
    state = g.brain_agent.get_state({"configurable": {"thread_id": thread_id}})
    msgs = (state.values or {}).get("messages", []) if state else []
    return [{"tool": getattr(m, "name", ""), "output": str(m.content)} for m in msgs if getattr(m, "type", "") == "tool"]


def cmd_brain(a) -> None:
    import uuid

    import main

    g = main.CourseLangGraph()
    wanted = set(a.qids.split(",")) if a.qids else None
    with Path(a.out).open("w", encoding="utf-8") as f:
        for q in _questions(a.questions):
            if wanted and q["qid"] not in wanted:
                continue
            for rep in range(a.repeat):
                t = time.monotonic()
                tid = f"p0-eval-{q['qid']}-{uuid.uuid4().hex[:8]}"
                reply = g.invoke(q["query"], thread_id=tid)
                f.write(json.dumps({"qid": q["qid"], "rep": rep, "query": q["query"],
                                    "expect_reply": q.get("expect_reply"), "seconds": round(time.monotonic() - t, 1),
                                    "reply": reply, "tools": _tool_outputs(g, tid)}, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{q['qid']}#{rep} {time.monotonic() - t:.1f}s", flush=True)


def main_() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--questions", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("run")
    p.add_argument("--plans", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("score")
    p.add_argument("--questions", nargs="+", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--base")
    p = sub.add_parser("brain")
    p.add_argument("--questions", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--qids", default="")
    p.add_argument("--repeat", type=int, default=1, help="runs per question, to see how stable a reply is")
    a = ap.parse_args()
    {"plan": cmd_plan, "run": cmd_run, "score": cmd_score, "brain": cmd_brain}[a.cmd](a)


if __name__ == "__main__":
    main_()
