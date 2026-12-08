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
    check(paths.EMBED_MODEL == "intfloat/multilingual-e5-large-instruct", "embed_model 是檢索實際用的 e5")
    check(paths.EMBED_DIM == 1024 and paths.BM25_TOKENS == "char12", "embed_dim 與 bm25_tokens")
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


if __name__ == "__main__":
    test_contract_path_from_env()
    test_contract_loaded()
    test_matching_meta_passes()
    test_each_mismatch_is_caught()
    test_unreachable_database_is_actionable()
    print(f"\n結果:{_PASS} passed, {_FAIL} failed")
    raise SystemExit(1 if _FAIL else 0)
