"""Plain runner for the course_search tests (ported from scheduling_test, written for pytest).

    if __name__ == "__main__":
        run(globals())

Runs every test_* function in the module and prints the same summary line as the other tests
here. A test returning a string reports it as skipped. raises() stands in for pytest.raises.
"""
from __future__ import annotations

import re
import traceback
from contextlib import contextmanager


@contextmanager
def raises(exc: type[BaseException], match: str | None = None):
    try:
        yield
    except exc as e:
        if match and not re.search(match, str(e)):
            raise AssertionError(f"{exc.__name__} raised, but {str(e)!r} does not match {match!r}") from e
        return
    raise AssertionError(f"{exc.__name__} not raised")


def run(namespace: dict) -> None:
    passed = failed = skipped = 0
    for name, fn in list(namespace.items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        try:
            result = fn()
        except Exception:  # noqa: BLE001 - report every failing test, not only the first
            failed += 1
            print(f"  ✗ FAIL: {name}")
            traceback.print_exc(limit=3)
            continue
        if isinstance(result, str):
            skipped += 1
            print(f"  - {name}: {result}")
        else:
            passed += 1
            print(f"  ✓ {name}")
    print(f"\n結果:{passed} passed, {failed} failed, {skipped} skipped")
    raise SystemExit(1 if failed else 0)
