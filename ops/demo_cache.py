"""示範題快取的維護指令(utils/demo_cache.py)。在一次性的行程裡跑,快取目錄要可寫,DEMO_CACHE=on。

    python -m ops.demo_cache list                  # 每題有沒有目前資料包的快取
    python -m ops.demo_cache rebuild               # 刪掉目前資料包的快取,每題問一次並錄下
    python -m ops.demo_cache rebuild --only 2,5    # 只重錄第 2、5 題(編號見 list)
    python -m ops.demo_cache clear                 # 刪掉快取目錄裡所有的快取檔

部署端的 app 唯讀掛載快取目錄,只重播。rebuild 在這個行程裡自己載入檢索、建 Agent,走和 /api/ask 同一段程式
(app.generate_streaming:第一輪、新 session、同樣的錄製條件),所以呼叫的是同一個 Brain 與規劃器,
用同一台機器的裝置設定。-all 用 nccu-demo-cache 這個一次性服務跑(見 OPERATIONS.md)。

一題接一題問,不併發;一次最多 MAX_QUESTIONS 題。答案出錯或被核對更正的那題不會存,list 會顯示沒有快取,
log 的 demo cache recording 有原因。跑之前確認沒有人在用、Brain 主機沒有別的工作:這個行程有自己的排隊,
不會排在線上 app 的請求後面。
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
import uuid
from pathlib import Path

from utils.demo_cache import DemoCache, get_cache, read_questions

MAX_QUESTIONS = 12


def _selected(questions: list[str], only: str | None) -> list[int]:
    if not only:
        return list(range(len(questions)))
    try:
        picked = sorted({int(x) - 1 for x in only.split(",") if x.strip()})
    except ValueError:
        sys.exit("--only 要是逗號分隔的編號,例如 2,5")
    if any(i < 0 or i >= len(questions) for i in picked):
        sys.exit(f"--only 的編號要在 1 到 {len(questions)} 之間")
    return picked


async def record(cache: DemoCache, picked: list[int], ask=None) -> list[int]:
    """Ask each picked question once in a new session; the numbers (1-based) that were not saved.
    ask(question, session_id) yields SSE events; default: the app's own streaming path."""
    if ask is None:
        import app as app_module

        ask = app_module.generate_streaming
    failed = []
    for i in picked:
        q = cache.questions[i]
        cache._path(q).unlink(missing_ok=True)
        print(f"{i + 1:2d}. {q}", flush=True)
        t0 = time.monotonic()
        async for _ in ask(q, f"demo-cache-{uuid.uuid4()}"):
            pass
        saved = cache.load(q) is not None
        print(f"    {'已存' if saved else '沒有存'}({time.monotonic() - t0:.0f} 秒)", flush=True)
        if not saved:
            failed.append(i + 1)
    return failed


def _cache_or_exit(need_write: bool) -> DemoCache:
    cache = get_cache()
    if need_write and not cache.enabled:
        sys.exit("DEMO_CACHE 沒有開:錄製走和線上一樣的路,要 DEMO_CACHE=on。")
    if need_write and not cache.writable():
        sys.exit(f"快取目錄 {cache.dir} 寫不進去(部署端的 app 是唯讀掛載;請用可寫掛載的一次性行程跑)。")
    return cache


def cmd_list(_args) -> None:
    cache = _cache_or_exit(need_write=False)
    print(f"資料包:{cache.data_key()}  目錄:{cache.dir}")
    for i, q in enumerate(cache.questions, 1):
        entry = cache.load(q)
        print(f"{i:2d}. {'有(' + str(entry.get('recorded_at')) + ')' if entry else '沒有'}  {q}")


def cmd_rebuild(args) -> None:
    cache = _cache_or_exit(need_write=True)
    picked = _selected(cache.questions, args.only)
    if len(picked) > MAX_QUESTIONS:
        sys.exit(f"一次最多 {MAX_QUESTIONS} 題,這次選了 {len(picked)} 題;用 --only 分批。")
    import app  # noqa: F401 - logging and the app's setup first, so the search's load is logged like in the app
    from paths import check_contract
    from tools.retrieve import get_engine

    check_contract()
    get_engine()            # the app's lifespan does this; the search must be loaded before the first question
    print(f"資料包:{cache.data_key()}", flush=True)
    failed = asyncio.run(record(cache, picked))
    if failed:
        sys.exit(f"沒有存下的題目:{failed}。原因看 log 的 demo cache recording。")


def cmd_clear(_args) -> None:
    cache = _cache_or_exit(need_write=True)
    removed = 0
    for path in Path(cache.dir).glob("*.json"):
        path.unlink()
        removed += 1
    print(f"刪除 {removed} 個快取檔")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m ops.demo_cache", description="示範題快取")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(func=cmd_list)
    rebuild = sub.add_parser("rebuild")
    rebuild.add_argument("--only", help="只重錄這幾題,逗號分隔的編號(見 list)")
    rebuild.set_defaults(func=cmd_rebuild)
    sub.add_parser("clear").set_defaults(func=cmd_clear)
    args = parser.parse_args(argv)
    if not read_questions():
        sys.exit("ops/demo_questions.txt 沒有題目")
    args.func(args)


if __name__ == "__main__":
    main()
