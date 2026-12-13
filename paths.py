"""Settings and data paths. The single place this repo reads configuration.

Every setting has exactly one source:

  contract.yaml  properties of the DATA (model, dimension, semester, schema
                 version). Committed, identical in course-data-prep, and NOT
                 overridable by env — the whole point is that both sides agree.
  environment    properties of THIS MACHINE (database location, LLM host,
                 credentials, hardware) plus retrieval tuning knobs.

Import from here rather than calling os.getenv again elsewhere; two readers of one
setting can drift apart in their defaults.

Paths are anchored to this file, not the cwd: relative paths break when the server
or IDE starts from another directory.
"""
from __future__ import annotations

import json
import logging
import math
import os

import yaml
from dotenv import load_dotenv

# override=True: on the host .env wins. Containers get their values from compose.
load_dotenv(override=True)

# ── Removed settings (2026/12, the legacy search was removed) ────────────────

# Renamed: an old name left in .env or compose would be ignored and the default used instead
# (the planner would call the Brain Agent's endpoint, V4_DEVICE=cpu would load onto the GPU), so
# starting refuses and names the new one. Not read under the old name either: one name per setting.
RENAMED_SETTINGS = {
    "V4_PLANNER_MODEL": "PLANNER_MODEL",
    "V4_PLANNER_BASE_URL": "PLANNER_BASE_URL",
    "V4_PLANNER_API_KEY": "PLANNER_API_KEY",
    "V4_PLANNER_EXTRA": "PLANNER_EXTRA",
    "V4_PLANNER_TIMEOUT": "PLANNER_TIMEOUT",
    "V4_DEVICE": "SEARCH_DEVICE",
    "V4_RERANK": "SEARCH_RERANK",
    "V4_CPU_FALLBACK": "SEARCH_CPU_FALLBACK",
    "V4_FALLBACK_AFTER": "SEARCH_FALLBACK_AFTER",
    "V4_FALLBACK_COOLDOWN": "SEARCH_FALLBACK_COOLDOWN",
    "DOCKER_V4_PLANNER_BASE_URL": "DOCKER_PLANNER_BASE_URL",
}
# Gone with nothing in their place: the old search was the only reader. SEARCH_BACKEND and PLANNER
# changed what ran, so they refuse too; the others had no effect on course_search and only warn.
# EMBED_DEVICE is still CourseDataPrep's, so a shared .env may carry it.
REMOVED_SETTINGS = {
    "SEARCH_BACKEND": "只剩 course_search 一種檢索,回滾改用 ./deploy.sh rollback",
    # -all 的 PLANNER=off 不起 nccu-ollama,檢索改用原句與規則。2026/12/07 拿掉:規劃器一定要呼叫,
    # 失敗就回忙碌錯誤。留著它的部署會以為規劃器關掉了,其實每一題都打不存在的端點、回忙碌。
    "PLANNER": "規劃器不能關,端點設 PLANNER_BASE_URL;規劃器失敗時回忙碌錯誤,不再用原句與規則搜尋",
}
IGNORED_SETTINGS = ("USE_SQLITE", "EMBED_DEVICE", "RRF_K", "RRF_CANDIDATES")


def check_removed_settings(environ=os.environ) -> list[str]:
    """Raise on a renamed or removed setting; return the ignored ones that are set (warned about)."""
    problems = [f"{old} 已改名為 {RENAMED_SETTINGS[old]}" if old in RENAMED_SETTINGS
                else f"{old} 已移除(沒有對應的新名稱)"
                for old in sorted(environ) if old.startswith(("V4_", "DOCKER_V4_"))]
    problems += [f"{old} 已移除:{why}" for old, why in REMOVED_SETTINGS.items() if old in environ]
    if problems:
        raise ValueError("環境變數用了舊名稱,請改 .env 或 compose 後再啟動:\n"
                         + "\n".join(f"  - {p}" for p in problems))
    ignored = [name for name in IGNORED_SETTINGS if name in environ]
    if ignored:
        logging.getLogger(__name__).warning(
            "these settings no longer have any effect and are ignored: %s", ", ".join(ignored))
    return ignored


check_removed_settings()

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ── Data contract (contract.yaml — its values have no env overrides) ─────────

# Where the live copy is read from. The values still come only from that file; the
# environment can only move it. A deployment that swaps data releases (ops.deploy)
# keeps the live copy outside the source tree, so updating the code never touches it.
CONTRACT_PATH = os.getenv("CONTRACT_PATH") or os.path.join(PROJECT_ROOT, "contract.yaml")

with open(CONTRACT_PATH, encoding="utf-8") as _f:
    CONTRACT: dict = yaml.safe_load(_f)

SCHEMA_VERSION: int = CONTRACT["schema_version"]

COURSE_YEAR: str = str(CONTRACT["course_year"])
COURSE_SEMESTER: str = str(CONTRACT["course_semester"])

# The contract version this code reads (the release's course_struct schema). Keys that exist only
# in this version are read through require_contract(), never at import: ops.deploy must still start
# while the live file is the previous version, because it is what replaces that file.
REQUIRED_SCHEMA_VERSION = 10

# ── LLM (env) ────────────────────────────────────────────────────────────────

# 所有 LLM 都走 OpenAI 相容 API(LiteLLM proxy / Gemini / Ollama /v1 / vLLM / OpenAI)。
# 各家的 base URL 寫法見 .env.example。
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:4000/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# 型號**不要寫死在程式裡** —— 例如 Google 會讓舊型號對「新申請的金鑰」停用,
# 實測 gemini-2.5-flash 回 404「no longer available to new users」,而同一把金鑰
# 仍能列出 40 個可用模型。寫死的話，換一把金鑰就壞。
OPENAI_MODEL = os.getenv("OPENAI_MODEL")

# Brain Agent 的 thinking(OpenAI 相容 API 的 reasoning_effort)。空白 = 不送這個參數,端點用它自己的預設
# (gemma4 在 Ollama 上預設會 thinking)。none 關掉 thinking,回得快很多,輸出 token 也少。
# 只影響 Brain,規劃器不讀這個。
BRAIN_REASONING_EFFORTS = ("none", "low", "medium", "high")


def _brain_reasoning_effort() -> str | None:
    raw = (os.getenv("BRAIN_REASONING_EFFORT") or "").strip().lower()
    if not raw:
        return None
    if raw not in BRAIN_REASONING_EFFORTS:
        # 打錯字時寧可開機失敗:靜靜退回預設,會讓人以為已經關了 thinking
        raise RuntimeError(
            f"BRAIN_REASONING_EFFORT={raw!r} 不是 {', '.join(BRAIN_REASONING_EFFORTS)} 之一(留空 = 不送)")
    return raw


BRAIN_REASONING_EFFORT = _brain_reasoning_effort()

# ── External MCP tools (env) ─────────────────────────────────────────────────

# 使用者本人的 NCCU Moodle(Daniel 維護的 nccu-moodle-mcp,例如 http://localhost:3033/mcp)。
# 帳密**不在這裡**:每位使用者在網頁上自己登入,只存在後端記憶體(見 tools/session_moodle.py)。
# 留空 = 不啟用:agent 只有本地的課程工具,行為與加入 MCP 之前完全相同。
# 設了但連不上也只會 log 警告、照常啟動(見 tools/mcp_tools.py)。
MOODLE_MCP_URL = os.getenv("MOODLE_MCP_URL", "").strip()

# Moodle MCP 的白名單覆寫,逗號分隔的工具名。留空 = 用 tools/mcp_tools.py 的預設名單;
# 設了就整份取代預設。只放確認過是唯讀的工具;tools/mcp_tools.py 的 DENIED_MCP_TOOLS(例如 Moodle 的
# submit_assignment)優先於這裡,列進來也不會載入。
MOODLE_TOOL_ALLOWLIST = os.getenv("MOODLE_TOOL_ALLOWLIST", "")

# ── Data files ───────────────────────────────────────────────────────────────

USER_RECORD_JSON = os.getenv(
    "USER_RECORD_JSON", os.path.join(PROJECT_ROOT, "user_record.json")
)

# ── Database ─────────────────────────────────────────────────────────────────

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/academic",
)

# ── Course search (env) ──────────────────────────────────────────────────────


def _positive(name: str, default: str, cast, allow_zero: bool = False):
    """A numeric env setting; a value that is not a number, or is out of range, refuses to start.
    Empty means the default: compose passes ${X:-} for a variable missing from .env."""
    raw = os.getenv(name) or default
    try:
        value = cast(raw)
    except ValueError:
        value = None
    if value is None or not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name}={raw!r}: expected a number {'>= 0' if allow_zero else '> 0'}")
    return value


def _json_dict(name: str, default: str) -> dict:
    """A JSON-object env setting (extra request fields); anything else refuses to start."""
    raw = os.getenv(name) or default
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"{name}={raw!r}: not JSON ({e})") from None
    if not isinstance(value, dict):
        raise ValueError(f"{name}={raw!r}: expected a JSON object")
    return value


# 規劃器:只填主題、指名、系所、偏好、意圖(course_search/planner_open.py)。只有這一個端點(正式環境是
# llama.cpp 上的 qwen),失敗就回忙碌錯誤,不用原句與規則搜尋(course_search/planner_gate.py)。
# 空字串等於沒設(compose 對 .env 沒寫的變數傳 ${X:-});端點與金鑰預設跟 Brain Agent 同一個。
PLANNER_MODEL = os.getenv("PLANNER_MODEL") or "gemma4:e4b"
PLANNER_BASE_URL = os.getenv("PLANNER_BASE_URL") or OPENAI_BASE_URL
# 金鑰空白時,只有規劃器跟 Brain Agent 同一個端點才沿用 OPENAI_API_KEY;端點不同就不送 Authorization,
# 免得 Brain Agent 的金鑰(可能是雲端 API 的)被當 Bearer 送到另一台主機(例如規劃器主機)。
PLANNER_API_KEY = os.getenv("PLANNER_API_KEY") or (
    OPENAI_API_KEY or "" if PLANNER_BASE_URL.rstrip("/") == OPENAI_BASE_URL.rstrip("/") else "")
# 併進請求本體的欄位。預設關掉 Ollama 的 thinking(PORTING.md §5 量過 /v1 的 reasoning_effort: none);
# llama.cpp(qwen)不認 reasoning_effort,要用 {"chat_template_kwargs": {"enable_thinking": false}}。
PLANNER_EXTRA: dict = _json_dict("PLANNER_EXTRA", '{"reasoning_effort": "none"}')
# 一次呼叫最多等幾秒(p15 量到 qwen p95 3.8 秒)。逾時與 429、503 算忙碌,不重試;只有連線錯誤重試 1 次,
# 共用這個時間。只管規劃器;Brain Agent 走 utils/llm.py,不受影響。
PLANNER_TIMEOUT: float = _positive("PLANNER_TIMEOUT", "15", float)
# 同時送給規劃器的請求上限(規劃器主機是共用機,4 個 slot)。滿了就排隊,最多等 PLANNER_QUEUE_WAIT 秒,
# 等不到回忙碌錯誤。學生最多等 PLANNER_QUEUE_WAIT + PLANNER_TIMEOUT 秒才看到忙碌訊息。
PLANNER_MAX_CONCURRENT: int = _positive("PLANNER_MAX_CONCURRENT", "2", int)
PLANNER_QUEUE_WAIT: float = _positive("PLANNER_QUEUE_WAIT", "15", float, allow_zero=True)
# 最多幾個請求同時排隊,再多就立刻回忙碌。排隊的請求各佔 asyncio 預設 executor 一條執行緒
# (min(32, CPU 數 + 4),例如 24 核是 28),app.py 的 to_thread 也用它;20 加上進行中的 2 個留有餘裕。
PLANNER_MAX_QUEUE: int = _positive("PLANNER_MAX_QUEUE", "20", int, allow_zero=True)

# /api/ask 同時跑 Brain Agent 的上限(utils/ask_gate.py),對齊 Brain 所在 Ollama 的 OLLAMA_NUM_PARALLEL。
# 滿了就先進先出排隊,前端看到「前面還有 N 人」;排隊的已有 ASK_MAX_QUEUE 個就立刻回忙碌訊息。
ASK_MAX_CONCURRENT: int = _positive("ASK_MAX_CONCURRENT", "1", int)
ASK_MAX_QUEUE: int = _positive("ASK_MAX_QUEUE", "10", int, allow_zero=True)


def _on_off(name: str, default: str) -> bool:
    raw = (os.getenv(name) or default).strip().lower()
    if raw not in ("on", "off"):
        raise ValueError(f"{name}={raw!r}: expected on or off")
    return raw == "on"


# 示範題快取(utils/demo_cache.py):on 時,對話第一輪問到 demo_questions.txt 的題目就重播存好的回答,
# 不呼叫 Brain、規劃器,也不排隊。預設 off,展期才開。快取檔在 DEMO_CACHE_DIR(部署端資料目錄,不進 git)。
DEMO_CACHE: bool = _on_off("DEMO_CACHE", "off")
DEMO_CACHE_DIR = os.getenv("DEMO_CACHE_DIR") or os.path.join(PROJECT_ROOT, "data", "demo_cache")

# 選課助理的答案邊生成邊顯示(agents/answer_stream.py)。off(預設)= 跟以前一樣,最終答案整段一次送出。
# on = 生成中多送 answer_delta 草稿事件(只送過了送出閘門的完整行),最終答案照樣經過完整 L3 後整段送出、取代草稿。
STREAM_ANSWER: bool = _on_off("STREAM_ANSWER", "off")

# GPU 優先、沒有可用 VRAM 才退回 CPU(course_search/device.py)。
#   SEARCH_DEVICE  auto(預設):有 CUDA 且可用 VRAM >= 4 GB 才用 cuda;cuda / cpu 強制
#   SEARCH_RERANK  auto(預設):cuda 才重排;on / off 強制
SEARCH_DEVICE = os.getenv("SEARCH_DEVICE", "auto")
SEARCH_RERANK = os.getenv("SEARCH_RERANK", "auto")

# GPU 上的檢索出 GPU 類錯誤(CUDA OOM、CUDA error)時,改用 CPU 上的同一套檢索(同一份成品、fp32、
# 不重排)回答同一個請求(tools/retrieve.py)。CPU 也失敗就回通用錯誤訊息,細節只進 log。
#   SEARCH_CPU_FALLBACK  preload(預設):啟動時就載入 CPU 引擎;lazy:第一次 GPU 失敗才載入;off:不用 CPU 引擎。
#                    主引擎本來就在 CPU 時沒有第二層。
#   SEARCH_FALLBACK_AFTER / SEARCH_FALLBACK_COOLDOWN:同一層連續失敗幾次後冷卻幾秒(GPU 冷卻中改用 CPU,
#                    CPU 冷卻中回通用錯誤);冷卻結束只放一個請求去試。COOLDOWN=0 關掉冷卻。
SEARCH_CPU_FALLBACK = os.getenv("SEARCH_CPU_FALLBACK", "preload").strip().lower()
if SEARCH_CPU_FALLBACK not in ("preload", "lazy", "off"):
    raise ValueError(f"SEARCH_CPU_FALLBACK={SEARCH_CPU_FALLBACK!r}: expected preload, lazy or off")
SEARCH_FALLBACK_AFTER: int = _positive("SEARCH_FALLBACK_AFTER", "3", int)
SEARCH_FALLBACK_COOLDOWN: float = _positive("SEARCH_FALLBACK_COOLDOWN", "300", float, allow_zero=True)

# ── Deployment (ops.deploy) ─────────────────────────────────────────────────

# Where releases come from: a course-data-prep release folder (usually its
# releases/current, rsynced here) or an http(s) URL serving the same three files.
DEPLOY_SOURCE = os.getenv("DEPLOY_SOURCE", "")
DEPLOY_STAGE = os.getenv("DEPLOY_STAGE", os.path.join(PROJECT_ROOT, "db", "releases"))
# psql against the database server; `-d <database>` and ON_ERROR_STOP are appended.
DEPLOY_PSQL = os.getenv("DEPLOY_PSQL", "docker compose exec -T postgres psql -U postgres")
# Empty = do not restart (the app then still runs the old contract until restarted by hand).
# Recreate, not `restart`: compose bind-mounts contract.yaml as a single file, which pins the
# old inode; ops.deploy replaces the file atomically, so only a recreated container sees it.
DEPLOY_RESTART_CMD = os.getenv("DEPLOY_RESTART_CMD", "docker compose --profile app up -d --force-recreate app")
# Empty = skip the health check.
DEPLOY_HEALTH_URL = os.getenv("DEPLOY_HEALTH_URL", "http://localhost:8000/api/terms")


# ── Contract check ───────────────────────────────────────────────────────────


class ContractMismatch(RuntimeError):
    """Artifacts disagree with contract.yaml — refuse to start rather than rank wrongly."""


_PREP_HINT = (
    "資料由 course-data-prep repo 產生。請確認兩邊的 contract.yaml 一致,"
    "重跑一次準備流程後重新產生資料成品。"
)


def _compare(actual: dict, expected: dict, source: str) -> None:
    diffs = [
        f"  - {key}: 資料成品是 {actual.get(key)!r},contract.yaml 是 {value!r}"
        for key, value in expected.items()
        if str(actual.get(key)) != str(value)
    ]
    if diffs:
        raise ContractMismatch(
            f"資料成品({source})與 contract.yaml 不一致:\n"
            + "\n".join(diffs)
            + f"\n{_PREP_HINT}"
        )


def require_contract() -> dict:
    """The contract, once it is known to be the version this code reads; ContractMismatch if not.
    Comparing the file with the database is not enough: an old file matches an old database."""
    wanted = ("embed_model", "embed_dim", "bm25_tokens")
    missing = [k for k in wanted if k not in CONTRACT]
    if str(SCHEMA_VERSION) != str(REQUIRED_SCHEMA_VERSION) or missing:
        raise ContractMismatch(
            f"{CONTRACT_PATH} 是第 {SCHEMA_VERSION} 版 contract,這版程式需要第 {REQUIRED_SCHEMA_VERSION} 版"
            + (f"(缺 {'、'.join(missing)})" if missing else "")
            + "。\n請換上第 10 版的資料包(ops.deploy 會連 contract.yaml 一起換),或改回舊版程式。\n"
            f"{_PREP_HINT}"
        )
    return CONTRACT


def expected_schema_meta() -> dict:
    """The schema_meta values this code needs: every key of contract.yaml."""
    contract = require_contract()
    return {
        "schema_version": SCHEMA_VERSION,
        "course_year": COURSE_YEAR,
        "course_semester": COURSE_SEMESTER,
        "embed_model": contract["embed_model"],
        "embed_dim": int(contract["embed_dim"]),
        "bm25_tokens": contract["bm25_tokens"],
    }


def _check_pg_contract() -> None:
    import psycopg2

    try:
        conn = psycopg2.connect(DATABASE_URL)
    except psycopg2.Error as e:
        raise ContractMismatch(
            f"連不上 PostgreSQL({e})。請先 `docker compose up -d postgres`。"
        ) from e

    try:
        cur = conn.cursor()
        cur.execute("SELECT to_regclass('public.schema_meta')")
        if cur.fetchone()[0] is None:
            raise ContractMismatch(
                "資料庫沒有 schema_meta 表 —— 這個 DB 還沒被準備過(db/init/ 是空的?)。\n"
                "把 course-data-prep 產出的 .sql.gz 放進 ./db/init/,然後\n"
                "`docker compose down -v && docker compose up -d postgres`。\n"
                "(一定要 -v:還原只在 volume 全新時發生,否則新檔案不會生效也不會報錯。)\n"
                f"{_PREP_HINT}"
            )
        cur.execute("SELECT key, value FROM public.schema_meta")
        meta = dict(cur.fetchall())
        cur.close()
    finally:
        conn.close()

    _compare(meta, expected_schema_meta(), source="PostgreSQL schema_meta")


_checked = False


def check_contract(force: bool = False) -> None:
    """Check artifacts against contract.yaml. Runs once per process.

    Guards the silent failure: if the prep side re-embeds with a different model and
    this side doesn't follow, queries don't error — they just return unrelated courses.

    Memoised because app.py constructs CourseLangGraph per request and the PostgreSQL
    check opens a connection.
    """
    global _checked
    if _checked and not force:
        return
    require_contract()          # a wrong version is refused before the database is asked
    _check_pg_contract()
    _checked = True
