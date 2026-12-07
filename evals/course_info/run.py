"""PR-A 驗收:讀取課程細節的題目,main(course_detail_tool)與 PR-A(course_info_tool)各跑一次比較。

    python -m evals.course_info.run check  --questions evals/course_info/questions.jsonl
    python -m evals.course_info.run replay --questions evals/course_info/questions.jsonl \\
        --out <dir>/<branch>.jsonl --max-llm-calls 50

需要完整環境(資料庫、Brain Agent LLM、v4 規劃器),只在有完整環境的測試容器裡跑。
main 那次把這個資料夾掛進 main 的容器執行:只用到 main.py、harness.grounding,兩邊都有。

- check:只查資料庫、不呼叫 LLM。確認題目前提成立(`need: one_section` 的課名本學期只有一班,
  `many_sections` 至少兩班),不成立的題目要先換掉再跑 replay。
- replay:每個 turn 寫一行 JSON:用到的工具與工具輸出、模型原始回覆與送出的回覆、validation 事件、
  這個 turn 呼叫 Brain Agent LLM 的次數。累計次數到 --max-llm-calls 就停(Brain Agent LLM 的主機是共用的)。
  判定照 PLAN_p13_course_info.md Task 6 的定義人工做,這裡只負責留下判定需要的紀錄。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path

_OUTPUT_LIMIT = 6000


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check(questions: Path) -> int:
    import psycopg2

    from paths import COURSE_SEMESTER, COURSE_YEAR, DATABASE_URL

    conn = psycopg2.connect(DATABASE_URL)
    bad = 0
    try:
        cur = conn.cursor()
        for q in _rows(questions):
            if "need" not in q:
                continue
            cur.execute("SELECT count(DISTINCT id) FROM public.course WHERE name = %s AND y = %s AND s = %s",
                        (q["name"], COURSE_YEAR, COURSE_SEMESTER))
            n = cur.fetchone()[0]
            ok = n == 1 if q["need"] == "one_section" else n >= 2
            bad += not ok
            print(f"{q['qid']} {q['name']}: {n} 班 {'ok' if ok else '前提不成立,換題'}")
    finally:
        conn.close()
    return 1 if bad else 0


async def replay(questions: Path, out: Path, max_calls: int) -> None:
    from langchain_core.callbacks import BaseCallbackHandler

    import main
    from evals.grounding.replay import _Capture

    class _Count(BaseCallbackHandler):
        n = 0

        def on_chat_model_start(self, serialized, messages, *, metadata=None, **kwargs):
            if (metadata or {}).get("langgraph_node") == main.AGENT_NODE:
                _Count.n += 1

    capture = _Capture()
    outputs: list = []
    orig_finalize = capture._orig

    def finalize(content, thread_outputs, turn_outputs, user_input):
        outputs.append([(name, text[:_OUTPUT_LIMIT]) for name, text in turn_outputs])
        return orig_finalize(content, thread_outputs, turn_outputs, user_input)

    capture._orig = finalize
    main._finalize_answer = capture
    graph = main.CourseLangGraph()
    orig_config = graph._base_config

    def counting_config(*a, **kw):
        cfg = orig_config(*a, **kw)
        cfg["callbacks"] = [*(cfg.get("callbacks") or []), _Count()]
        return cfg

    graph._base_config = counting_config
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for q in _rows(questions):
            if _Count.n >= max_calls:
                print(f"到達 LLM 呼叫上限 {max_calls},停在 {q['qid']} 之前", flush=True)
                break
            thread_id = f"p13-{q['qid']}-{uuid.uuid4().hex[:8]}"
            for n, question in enumerate(q["turns"]):
                before_calls, before_cap = _Count.n, len(capture.calls)
                start = time.monotonic()
                try:
                    items = [x async for x in graph.astream(question, thread_id=thread_id)]
                    error = None
                except Exception as e:  # noqa: BLE001 — 記下來,繼續下一題
                    items, error = [], type(e).__name__
                call = capture.calls[before_cap] if len(capture.calls) > before_cap else {}
                record = {
                    "qid": q["qid"], "cat": q["cat"], "turn": n, "question": question, "error": error,
                    "elapsed_sec": round(time.monotonic() - start, 1), "llm_calls": _Count.n - before_calls,
                    "tool_outputs": outputs[before_cap] if len(outputs) > before_cap else [],
                    "validation": next((x for x in items if isinstance(x, dict) and x.get("type") == "validation"),
                                       None),
                    **call,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{q['qid']}#{n} tools={call.get('tools')} calls={record['llm_calls']} error={error}",
                      flush=True)
    print(f"Brain Agent LLM 呼叫共 {_Count.n} 次", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("check", "replay"))
    parser.add_argument("--questions", type=Path, default=Path("evals/course_info/questions.jsonl"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-llm-calls", type=int, default=50)
    args = parser.parse_args()
    if args.mode == "check":
        raise SystemExit(check(args.questions))
    if args.out is None:
        parser.error("replay 需要 --out")
    asyncio.run(replay(args.questions, args.out, args.max_llm_calls))
