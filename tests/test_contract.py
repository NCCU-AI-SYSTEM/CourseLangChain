"""contract.yaml 與資料成品的一致性檢查。

    uv run python -m tests.test_contract

沿用專案既有的 standalone 風格(自帶 check + 報表,不依賴 pytest)。

為什麼要測這個:兩個 repo 沒有共用程式碼,靠 contract.yaml 對齊。若 course-data-prep
換了 embedding 模型而這邊沒跟上,query 向量與庫裡的向量來自不同模型 —— 檢索**不會報錯**,
只會安靜地回一堆語意無關的課。所以「不一致必須大聲失敗」本身就得有測試釘住。
"""
from __future__ import annotations

import os
import tempfile

import paths

_PASS = 0
_FAIL = 0


def check(cond: bool, msg: str) -> None:
    global _PASS, _FAIL
    if cond:
        _PASS += 1
        print(f"  ✓ {msg}")
    else:
        _FAIL += 1
        print(f"  ✗ FAIL: {msg}")


def test_contract_loaded() -> None:
    print("[contract.yaml 載入]")
    check(paths.SCHEMA_VERSION == 10, "契約第 10 版")
    contract = paths.require_contract()
    check(contract["embed_model"] == "intfloat/multilingual-e5-large-instruct", "embed_model 是檢索實際用的 e5")
    check(contract["embed_dim"] == 1024 and contract["bm25_tokens"] == "char12", "embed_dim 與 bm25_tokens")
    check(set(paths.CONTRACT) == set(paths.expected_schema_meta()), "contract.yaml 的每個鍵都和資料庫比對")
    check(paths.COURSE_YEAR.isdigit(), "course_year 是數字字串")
    check(paths.COURSE_SEMESTER.isdigit(), "course_semester 是數字字串")


def _compare_with(**overrides):
    """拿 schema_meta 的期望值改幾欄,跑一次比對;回傳錯誤訊息或 None。"""
    expected = paths.expected_schema_meta()
    meta = {k: str(v) for k, v in expected.items()} | {k: str(v) for k, v in overrides.items()}
    try:
        paths._compare(meta, expected, source="test schema_meta")
        return None
    except paths.ContractMismatch as e:
        return str(e)


def test_matching_meta_passes() -> None:
    print("[schema_meta 一致時放行]")
    check(_compare_with() is None, "完全一致 → 不 raise")


def test_each_mismatch_is_caught() -> None:
    print("[每個欄位不一致都要被抓到]")
    cases = {
        "schema_version": 999,
        "course_year": "999",
        "course_semester": "9",
        "embed_model": "some/other-model",
        "embed_dim": 7,
        "bm25_tokens": "jieba",
    }
    check(set(cases) == set(paths.expected_schema_meta()), "每個比對欄位都有案例")
    for field, bad_value in cases.items():
        err = _compare_with(**{field: bad_value})
        check(err is not None, f"{field} 不符 → raise ContractMismatch")
        if err:
            check(field in err, f"{field} 的錯誤訊息點名該欄位")
            check("course-data-prep" in err, f"{field} 的錯誤訊息指向 course-data-prep")


def test_unreachable_database_is_actionable() -> None:
    print("[連不上資料庫時給可行動的訊息]")
    original = paths.DATABASE_URL
    paths.DATABASE_URL = "postgresql://ci:ci@127.0.0.1:1/ci"
    try:
        paths._check_pg_contract()
        err = None
    except paths.ContractMismatch as e:
        err = str(e)
    finally:
        paths.DATABASE_URL = original
    check(err is not None, "連不上 → raise ContractMismatch")
    check(err is not None and "docker compose up -d postgres" in err, "訊息說要先起 postgres")


def test_contract_path_from_env() -> None:
    """CONTRACT_PATH only moves the file: paths reads every value from that one file."""
    import subprocess
    import sys

    print("[CONTRACT_PATH]")
    probe = "import paths; print(paths.CONTRACT_PATH); print(paths.SCHEMA_VERSION)"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "contract.yaml"), encoding="utf-8") as f:
        text = f.read()
    with tempfile.TemporaryDirectory() as d:
        live = os.path.join(d, "contract.yaml")
        with open(live, "w", encoding="utf-8") as f:   # a recognisable schema_version
            f.write(text.replace(f"schema_version: {paths.SCHEMA_VERSION}", "schema_version: 9999", 1))
        env = {**os.environ, "CONTRACT_PATH": live}
        out = subprocess.run([sys.executable, "-c", probe], cwd=root, env=env,
                             capture_output=True, text=True, check=True).stdout.split()
        check(out == [live, "9999"], "CONTRACT_PATH 指向的檔案取代 repo 內的那份")
    env = {k: v for k, v in os.environ.items() if k != "CONTRACT_PATH"}
    out = subprocess.run([sys.executable, "-c", probe], cwd=root, env=env,
                         capture_output=True, text=True, check=True).stdout.split()
    check(out[0] == os.path.join(root, "contract.yaml"), "沒設 CONTRACT_PATH 時讀 repo 內的 contract.yaml")


_V9 = """schema_version: 9
embed_model: BAAI/bge-base-zh-v1.5
embed_dim: 768
sqlite_embed_model: BAAI/bge-m3
course_year: "115"
course_semester: "1"
v4_embed_model: intfloat/multilingual-e5-large-instruct
v4_embed_dim: 1024
v4_bm25_tokens: char12
"""


def test_version_9_live_contract_imports_but_is_refused() -> None:
    """A deployment still holds the version 9 file when the new image first runs: ops.deploy must
    import (it is what replaces the file), and the app must refuse with a message saying why."""
    import subprocess
    import sys

    print("[線上還是第 9 版 contract]")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    probe = ("import paths, ops.deploy\n"
             "print('imported')\n"
             "try:\n"
             "    paths.check_contract()\n"
             "except paths.ContractMismatch as e:\n"
             "    print(e)\n")
    with tempfile.TemporaryDirectory() as d:
        live = os.path.join(d, "contract.yaml")
        with open(live, "w", encoding="utf-8") as f:
            f.write(_V9)
        env = {**os.environ, "CONTRACT_PATH": live, "DATABASE_URL": "postgresql://ci:ci@127.0.0.1:1/ci"}
        r = subprocess.run([sys.executable, "-c", probe], cwd=root, env=env, capture_output=True, text=True)
    check(r.returncode == 0 and r.stdout.startswith("imported"), "paths 與 ops.deploy 匯得進來")
    check("第 10 版" in r.stdout and "第 9 版" in r.stdout and live in r.stdout,
          "check_contract 拒絕,訊息寫出版本與檔案位置")
    check("PostgreSQL" not in r.stdout.split("\n")[1], "版本不對就不必先連資料庫")


def test_version_9_is_refused_even_when_the_database_agrees() -> None:
    print("[第 9 版 contract 配第 9 版資料庫也拒絕]")
    original, version = paths.CONTRACT, paths.SCHEMA_VERSION
    paths.CONTRACT = {**original, "schema_version": 9}     # every other key is there
    paths.SCHEMA_VERSION = 9
    try:
        paths.expected_schema_meta()
        refused = False
    except paths.ContractMismatch:
        refused = True
    finally:
        paths.CONTRACT, paths.SCHEMA_VERSION = original, version
    check(refused, "版本號不是 10 → raise ContractMismatch")


if __name__ == "__main__":
    test_version_9_live_contract_imports_but_is_refused()
    test_version_9_is_refused_even_when_the_database_agrees()
    test_contract_path_from_env()
    test_contract_loaded()
    test_matching_meta_passes()
    test_each_mismatch_is_caught()
    test_unreachable_database_is_actionable()
    print(f"\n結果:{_PASS} passed, {_FAIL} failed")
    raise SystemExit(1 if _FAIL else 0)
