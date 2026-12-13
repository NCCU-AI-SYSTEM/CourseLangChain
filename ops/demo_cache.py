"""示範題快取的維護指令(utils/demo_cache.py)。在跑著 app 的同一台機器、同一份 DEMO_CACHE_DIR 上執行。

    python -m ops.demo_cache list                  # 每題有沒有目前資料包的快取
    python -m ops.demo_cache rebuild               # 刪掉目前資料包的快取,每題透過 app 問一次並錄下
    python -m ops.demo_cache rebuild --only 2,5    # 只重錄第 2、5 題(編號見 list)
    python -m ops.demo_cache clear                 # 刪掉快取目錄裡所有的快取檔

rebuild 走正常的 /api/ask(新的 session、第一輪),和學生問的是同一條路:會排隊、會呼叫 Brain 與規劃器。
一題接一題問,不併發;一次最多 MAX_QUESTIONS 題。app 要先以 DEMO_CACHE=on 啟動。
答案出錯或被核對更正的那題不會存,list 會顯示沒有快取,看 app 的 log(demo cache recording)找原因。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

import httpx

from utils.demo_cache import DemoCache, read_questions

MAX_QUESTIONS = 12
ANSWER_TIMEOUT_SEC = 900.0


def _health(url: str) -> dict:
    resp = httpx.get(f"{url}/api/health", timeout=30)
    resp.raise_for_status()
    status = resp.json().get("demo_cache") or {}
    if not status.get("enabled"):
        sys.exit("app 的 DEMO_CACHE 沒有開(要 DEMO_CACHE=on 啟動),不錄。")
    if not status.get("data_key"):
        sys.exit(f"app 回報的示範題快取狀態有誤:{status}")
    return status


def _cache(directory: str, data_key: str) -> DemoCache:
    return DemoCache(directory, True, data_key=lambda: data_key)


def _ask(url: str, question: str) -> tuple[bool, float]:
    """問一題,讀到結束記號為止;(有沒有正常結束, 秒數)。"""
    params = {"question": question, "session_id": f"demo-cache-{uuid.uuid4()}", "stream": "true"}
    t0 = time.monotonic()
    timeout = httpx.Timeout(ANSWER_TIMEOUT_SEC, connect=30)
    with httpx.stream("GET", f"{url}/api/ask", params=params, timeout=timeout) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line.startswith("data: "):
                continue
            payload = json.loads(line[len("data: "):])
            if payload.get("type") == "queue" and "started" not in payload:
                print(f"    排隊中,前面還有 {payload.get('ahead')} 人", flush=True)
            if payload.get("data") == "SPECIAL_END_TOKEN":
                return True, time.monotonic() - t0
    return False, time.monotonic() - t0


def _selected(questions: list[str], only: str | None) -> list[int]:
    if not only:
        return list(range(len(questions)))
    picked = sorted({int(x) - 1 for x in only.split(",") if x.strip()})
    if any(i < 0 or i >= len(questions) for i in picked):
        sys.exit(f"--only 的編號要在 1 到 {len(questions)} 之間")
    return picked


def cmd_list(args) -> None:
    status = _health(args.url)
    cache = _cache(args.dir, status["data_key"])
    print(f"資料包:{status['data_key']}  命中 {status.get('hits', 0)} 次")
    for i, q in enumerate(cache.questions, 1):
        entry = cache.load(q)
        mark = f"有({entry.get('recorded_at')})" if entry else "沒有"
        print(f"{i:2d}. {mark}  {q}")


def cmd_rebuild(args) -> None:
    status = _health(args.url)
    cache = _cache(args.dir, status["data_key"])
    picked = _selected(cache.questions, args.only)
    if len(picked) > MAX_QUESTIONS:
        sys.exit(f"一次最多 {MAX_QUESTIONS} 題,這次選了 {len(picked)} 題;用 --only 分批。")
    failed = []
    for i in picked:
        q = cache.questions[i]
        cache._path(q).unlink(missing_ok=True)
        print(f"{i + 1:2d}. {q}", flush=True)
        try:
            ended, sec = _ask(args.url, q)
        except httpx.HTTPError as e:
            ended, sec = False, 0.0
            print(f"    連線失敗:{type(e).__name__}")
        saved = cache.load(q) is not None
        print(f"    {'已存' if saved else '沒有存'}({sec:.0f} 秒{'' if ended else ',沒有正常結束'})", flush=True)
        if not saved:
            failed.append(i + 1)
    if failed:
        sys.exit(f"沒有存下的題目:{failed}。原因看 app log 的 demo cache recording。")


def cmd_clear(args) -> None:
    removed = 0
    for path in Path(args.dir).glob("*.json"):
        path.unlink()
        removed += 1
    print(f"刪除 {removed} 個快取檔")


def main(argv: list[str] | None = None) -> None:
    import paths as P

    parser = argparse.ArgumentParser(prog="python -m ops.demo_cache", description="示範題快取")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="app 的位址(預設本機 8000)")
    parser.add_argument("--dir", default=P.DEMO_CACHE_DIR, help="快取目錄(預設 DEMO_CACHE_DIR)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(func=cmd_list)
    rebuild = sub.add_parser("rebuild")
    rebuild.add_argument("--only", help="只重錄這幾題,逗號分隔的編號(見 list)")
    rebuild.set_defaults(func=cmd_rebuild)
    sub.add_parser("clear").set_defaults(func=cmd_clear)
    args = parser.parse_args(argv)
    if len(read_questions()) == 0:
        sys.exit("ops/demo_questions.txt 沒有題目")
    args.func(args)


if __name__ == "__main__":
    main()
