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
or IDE starts from another directory (SQLite quietly creates an empty db).
"""
from __future__ import annotations

import json
import math
import os
from warnings import deprecated

import yaml
from dotenv import load_dotenv

# override=True: on the host .env wins. Containers get their values from compose.
load_dotenv(override=True)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ── Data contract (contract.yaml — its values have no env overrides) ─────────

# Where the live copy is read from. The values still come only from that file; the
# environment can only move it. A deployment that swaps data releases (ops.deploy)
# keeps the live copy outside the source tree, so updating the code never touches it.
CONTRACT_PATH = os.getenv("CONTRACT_PATH") or os.path.join(PROJECT_ROOT, "contract.yaml")

with open(CONTRACT_PATH, encoding="utf-8") as _f:
    CONTRACT: dict = yaml.safe_load(_f)

SCHEMA_VERSION: int = CONTRACT["schema_version"]
EMBED_MODEL: str = CONTRACT["embed_model"]
EMBED_DIM: int = int(CONTRACT["embed_dim"])
SQLITE_EMBED_MODEL: str = CONTRACT["sqlite_embed_model"]

COURSE_YEAR: str = str(CONTRACT["course_year"])
COURSE_SEMESTER: str = str(CONTRACT["course_semester"])

# The v4 schema (SEARCH_BACKEND=v4). Queries are encoded with this model; a mismatch ranks
# nonsense without erroring, so check_contract compares these too.
V4_EMBED_MODEL: str = CONTRACT["v4_embed_model"]
V4_EMBED_DIM: int = int(CONTRACT["v4_embed_dim"])
V4_BM25_TOKENS: str = CONTRACT["v4_bm25_tokens"]

# ── LLM (env) ────────────────────────────────────────────────────────────────

# 所有 LLM 都走 OpenAI 相容 API(LiteLLM proxy / Gemini / Ollama /v1 / vLLM / OpenAI)。
# 各家的 base URL 寫法見 .env.example。
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:4000/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# 型號**不要寫死在程式裡** —— 例如 Google 會讓舊型號對「新申請的金鑰」停用,
# 實測 gemini-2.5-flash 回 404「no longer available to new users」,而同一把金鑰
# 仍能列出 40 個可用模型。寫死的話，換一把金鑰就壞。
OPENAI_MODEL = os.getenv("OPENAI_MODEL")

# ── External MCP tools (env) ─────────────────────────────────────────────────

# 另一組維護的校內網站檢索服務(MCP streamable HTTP 端點,例如 http://localhost:8765/mcp)。
# 留空 = 不啟用:agent 只有本地的課程工具,行為與加入 MCP 之前完全相同。
# 設了但連不上也只會 log 警告、照常啟動(見 tools/mcp_tools.py)。
CAMPUS_WEB_MCP_URL = os.getenv("CAMPUS_WEB_MCP_URL", "").strip()

# 使用者本人的 NCCU Moodle(Daniel 維護的 nccu-moodle-mcp,例如 http://localhost:3033/mcp)。
# 帳密**不在這裡**:每位使用者在網頁上自己登入,只存在後端記憶體(見 tools/session_moodle.py)。
# 留空 = 不啟用。
MOODLE_MCP_URL = os.getenv("MOODLE_MCP_URL", "").strip()

# 外部 MCP 工具的白名單覆寫,逗號分隔的工具名。留空 = 用 tools/mcp_tools.py 的預設名單;
# 設了就整份取代預設。只放確認過是唯讀的工具;tools/mcp_tools.py 的 DENIED_MCP_TOOLS(例如 Moodle 的
# submit_assignment)優先於這裡,列進來也不會載入。
CAMPUS_WEB_TOOL_ALLOWLIST = os.getenv("CAMPUS_WEB_TOOL_ALLOWLIST", "")
MOODLE_TOOL_ALLOWLIST = os.getenv("MOODLE_TOOL_ALLOWLIST", "")

# ── Data files ───────────────────────────────────────────────────────────────

DATA_DB = os.path.join(PROJECT_ROOT, "data.db")

FAISS_INDEX_DIR = os.path.join(PROJECT_ROOT, "faiss_index")
COURSES_JSONL = os.path.join(PROJECT_ROOT, "courses.jsonl")
FAISS_META_JSON = os.path.join(FAISS_INDEX_DIR, "meta.json")

USER_RECORD_JSON = os.getenv(
    "USER_RECORD_JSON", os.path.join(PROJECT_ROOT, "user_record.json")
)

# ── Backend selection ────────────────────────────────────────────────────────

USE_SQLITE = os.getenv("USE_SQLITE", "false").lower() == "true"

SQLITE_DEPRECATION_MSG = (
    "SQLite + FAISS 路徑已棄用,將於後續版本移除。"
    "PostgreSQL 路徑已具備同等的 BM25 + 向量 RRF 混合檢索,且只需要一份 dump。"
    "請改用 USE_SQLITE=false(docker compose up -d postgres)。"
)

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/academic",
)

# ── Search backend (env) ─────────────────────────────────────────────────────


def _positive(name: str, default: str, cast, allow_zero: bool = False):
    """A numeric env setting; a value that is not a number, or is out of range, refuses to start."""
    raw = os.getenv(name, default)
    try:
        value = cast(raw)
    except ValueError:
        value = None
    if value is None or not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name}={raw!r}: expected a number {'>= 0' if allow_zero else '> 0'}")
    return value


# legacy = BM25 + bge 切段向量 RRF,條件由 text_to_sql_tool 產生(tools/retrieve.py 舊路徑)。
# v4     = v5 設定(course_search/):規劃器 + 規則、e5 向量、GPU 上重排。
# 預設 legacy,驗收過才切 v4;改回 legacy 並重啟就回退。
SEARCH_BACKEND = os.getenv("SEARCH_BACKEND", "legacy").strip().lower()
if SEARCH_BACKEND not in ("legacy", "v4"):
    raise ValueError(f"SEARCH_BACKEND={SEARCH_BACKEND!r}: expected legacy or v4")

# 規劃器:小模型,只填主題、指名、系所、偏好、意圖(course_search/planner_open.py)。
# 端點預設跟 Brain Agent 同一個(OpenAI 相容);LiteLLM 要多加一條這個模型的路由。
V4_PLANNER_MODEL = os.getenv("V4_PLANNER_MODEL", "gemma4:e4b")
V4_PLANNER_BASE_URL = os.getenv("V4_PLANNER_BASE_URL", OPENAI_BASE_URL)
V4_PLANNER_API_KEY = os.getenv("V4_PLANNER_API_KEY", OPENAI_API_KEY or "")
# 併進請求本體的欄位。預設關掉 thinking(PORTING.md §5 量過 Ollama /v1 的 reasoning_effort: none)。
V4_PLANNER_EXTRA: dict = json.loads(os.getenv("V4_PLANNER_EXTRA") or '{"reasoning_effort": "none"}')
# 規劃器一次請求最多等幾秒(含 429 重試),逾時就只用原句與規則搜尋。只管規劃器;
# Brain Agent 走 utils/llm.py,不受影響。端點卡住(例如 docker pause)時,這就是使用者多等的時間。
V4_PLANNER_TIMEOUT: float = _positive("V4_PLANNER_TIMEOUT", "20", float)

# GPU 優先、沒有可用 VRAM 才退回 CPU(course_search/device.py)。
#   V4_DEVICE  auto(預設):有 CUDA 且可用 VRAM >= 4 GB 才用 cuda;cuda / cpu 強制
#   V4_RERANK  auto(預設):cuda 才重排;on / off 強制
V4_DEVICE = os.getenv("V4_DEVICE", "auto")
V4_RERANK = os.getenv("V4_RERANK", "auto")

# GPU 上的 v5 檢索出 GPU 類錯誤(CUDA OOM、CUDA error)時,改用 CPU 上的 v5(同一份成品、fp32、
# 不重排)回答同一個請求(tools/retrieve.py)。CPU 也失敗就回通用錯誤訊息,細節只進 log。
#   V4_CPU_FALLBACK  preload(預設):啟動時就載入 CPU 引擎;lazy:第一次 GPU 失敗才載入;off:不用 CPU 引擎。
#                    主引擎本來就在 CPU 時沒有第二層。
#   V4_FALLBACK_AFTER / V4_FALLBACK_COOLDOWN:同一層連續失敗幾次後冷卻幾秒(GPU 冷卻中改用 CPU,
#                    CPU 冷卻中回通用錯誤);冷卻結束只放一個請求去試。COOLDOWN=0 關掉冷卻。
V4_CPU_FALLBACK = os.getenv("V4_CPU_FALLBACK", "preload").strip().lower()
if V4_CPU_FALLBACK not in ("preload", "lazy", "off"):
    raise ValueError(f"V4_CPU_FALLBACK={V4_CPU_FALLBACK!r}: expected preload, lazy or off")
V4_FALLBACK_AFTER: int = _positive("V4_FALLBACK_AFTER", "3", int)
V4_FALLBACK_COOLDOWN: float = _positive("V4_FALLBACK_COOLDOWN", "300", float, allow_zero=True)

# ── Retrieval tuning ─────────────────────────────────────────────────────────

RRF_K = int(os.getenv("RRF_K", "60"))
RRF_CANDIDATES = int(os.getenv("RRF_CANDIDATES", "50"))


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


@deprecated(SQLITE_DEPRECATION_MSG)
def _check_sqlite_contract() -> None:
    if not os.path.exists(FAISS_META_JSON):
        raise ContractMismatch(
            f"找不到 {FAISS_META_JSON}(USE_SQLITE=true 需要 faiss_index/)。\n{_PREP_HINT}"
        )
    with open(FAISS_META_JSON, encoding="utf-8") as f:
        meta = json.load(f)
    _compare(
        meta,
        {
            "schema_version": SCHEMA_VERSION,
            "sqlite_embed_model": SQLITE_EMBED_MODEL,
            "course_year": COURSE_YEAR,
            "course_semester": COURSE_SEMESTER,
        },
        source=FAISS_META_JSON,
    )


def _check_pg_contract() -> None:
    import psycopg2

    try:
        conn = psycopg2.connect(DATABASE_URL)
    except psycopg2.Error as e:
        raise ContractMismatch(
            f"連不上 PostgreSQL({e})。請先 `docker compose up -d postgres`,"
            f"或改用 USE_SQLITE=true。"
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

    _compare(
        meta,
        {
            "schema_version": SCHEMA_VERSION,
            "embed_model": EMBED_MODEL,
            "embed_dim": EMBED_DIM,
            "course_year": COURSE_YEAR,
            "course_semester": COURSE_SEMESTER,
            "v4_embed_model": V4_EMBED_MODEL,
            "v4_embed_dim": V4_EMBED_DIM,
            "v4_bm25_tokens": V4_BM25_TOKENS,
        },
        source="PostgreSQL schema_meta",
    )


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
    if USE_SQLITE:
        _check_sqlite_contract()
    else:
        _check_pg_contract()
    _checked = True
