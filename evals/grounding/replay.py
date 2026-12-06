"""P0-6 驗收:真實 Brain Agent 回覆在 grounding 前後的錯誤率。

    python -m evals.grounding.replay --questions evals/grounding/questions.jsonl --out <dir>/replay.jsonl

需要完整環境(資料庫、Brain Agent LLM、v4 規劃器),只在 hopelab 的測試容器裡跑。
每個 turn 寫一行 JSON:
- `raw_status` / `raw_issues`:模型原始回覆的核對結果(= grounding 前的錯誤)
- `final_status`:送出的文字再用同一份證據核對一次,規則涵蓋的主張應該全部是 ok
- `validation`:前端收到的 validation 事件(沒有就是 null)
- `raw_answer` / `final_answer`:人工抽樣用。題目是測試題,不是使用者資料;結果檔在測試結束後刪除。

多輪題(turns 多於一個)共用同一個 thread_id。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from collections import Counter
from pathlib import Path

import main
from harness.grounding import build_evidence, ground_answer


class _Capture:
    """包住 main._finalize_answer,記下它拿到的原始回覆與證據。"""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self._orig = main._finalize_answer

    def __call__(self, content, thread_outputs, turn_outputs, user_input):
        text, event = self._orig(content, thread_outputs, turn_outputs, user_input)
        ev = build_evidence(thread_outputs, turn_outputs, user_input)
        raw = ground_answer(content, ev)
        final = ground_answer(text, ev)
        self.calls.append({
            "raw_answer": content,
            "final_answer": text,
            "raw_status": raw.status,
            "raw_issues": [{"code": i.code, "course": i.course} for i in raw.issues],
            "final_status": final.status,
            "tools": [name for name, _ in turn_outputs],
            "evidence_ids": len(ev.ids),
            "evidence_facts": len(ev.facts),
        })
        return text, event


async def _run_turn(agent, question: str, thread_id: str) -> tuple[list, float]:
    start = time.monotonic()
    items = [x async for x in agent.astream(question, thread_id=thread_id)]
    return items, round(time.monotonic() - start, 1)


async def _main(questions: Path, out: Path) -> None:
    capture = _Capture()
    main._finalize_answer = capture
    agent = main.CourseLangGraph()
    rows = [json.loads(line) for line in questions.read_text().splitlines() if line.strip()]
    out.parent.mkdir(parents=True, exist_ok=True)
    summary: Counter = Counter()
    with out.open("w") as f:
        for q in rows:
            thread_id = f"p06-{q['qid']}-{uuid.uuid4().hex[:8]}"
            for n, question in enumerate(q["turns"]):
                before = len(capture.calls)
                try:
                    items, elapsed = await _run_turn(agent, question, thread_id)
                    error = None
                except Exception as e:  # noqa: BLE001 — 記下來,繼續下一題
                    items, elapsed, error = [], 0.0, type(e).__name__
                call = capture.calls[before] if len(capture.calls) > before else {}
                validation = next((x for x in items if isinstance(x, dict) and x.get("type") == "validation"), None)
                record = {"qid": q["qid"], "turn": n, "intent": q["intent"], "question": question,
                          "elapsed_sec": elapsed, "error": error, "validation": validation, **call}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                summary[f"raw:{call.get('raw_status', 'none')}"] += 1
                summary[f"final:{call.get('final_status', 'none')}"] += 1
                for issue in call.get("raw_issues", []):
                    summary[f"issue:{issue['code']}"] += 1
                print(f"{q['qid']}#{n} {elapsed}s raw={call.get('raw_status')} final={call.get('final_status')} "
                      f"error={error}", flush=True)
    print(json.dumps(dict(sorted(summary.items())), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, default=Path("evals/grounding/questions.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(_main(args.questions, args.out))
