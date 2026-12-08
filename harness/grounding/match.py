"""把回覆裡的一列(或一塊條列)對到證據裡的一門課,並算出要更正的欄位。

同一門課(同一個 course_id)可能有好幾筆事實:retrieve、course_info、前提檢查各寫一次,
字串格式不同(`3` / `3 學分`)、詳略不同(前提檢查只列被問的那位老師)。它們是同一門課,
不算同名多班,所以先依 course_id 併成一組(`Group`):
- 回覆的值只要跟組內任何一筆一致就算對;
- 要更正時,用組內 `rank` 最小(結構化程度最高)且有值的那筆。
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from . import normalize as nz
from .claims import extract_course_ids, extract_subject_codes
from .evidence import CourseFact

Group = tuple[CourseFact, ...]  # 同一門課的事實,依 rank 排好


@dataclass(frozen=True)
class Fields:
    """一列或一塊條列裡模型寫的值;欄位不存在為 None。"""

    name: str
    teacher: str | None
    time: str | None
    credits: str | None
    course_id: str | None = None


CHECKS = (
    ("time", nz.time_key, "time_mismatch"),
    ("credits", nz.credits_key, "credits_mismatch"),
    ("teacher", nz.teacher_key, "teacher_mismatch"),
)
_KEYS = {attr: key for attr, key, _ in CHECKS}


# 課名的寬鬆比對只在逐字比對不到時用,而且只去掉兩種附加物:內容是課號的括號,
# 以及英文課名(括號裡或結尾)。(一)(二)、上下、甲乙、I II、A B 這類等級是課名的一部分,
# 去掉會讓「英文(二)」對到「英文(一)」,所以保留(pZ 複查)。
_ID_PARENS = re.compile(r"\(\s*(?:\d{4}[0-9A-Za-z]{9}|[0-9A-Za-z]{9})\s*\)")
_ENGLISH_PARENS = re.compile(r"\(\s*([A-Za-z][A-Za-z .,:&'/\-]*)\s*\)")
_ENGLISH_TAIL = re.compile(r"\s+([A-Za-z][A-Za-z0-9 .,:&'/\-]*)$")
_ORDINAL = re.compile(r"(?:[IVXivx]+|[A-Za-z]|\d+)")


def _is_english_name(text: str) -> bool:
    """英文課名,不是等級(I、II、A、B、1、2)。"""
    words = text.split()
    return sum(c.isalpha() for c in text) >= 3 and not all(_ORDINAL.fullmatch(w) for w in words)


def _loose(name: str | None) -> str:
    text = _ID_PARENS.sub("", unicodedata.normalize("NFKC", str(name or "")))
    text = _ENGLISH_PARENS.sub(lambda m: "" if _is_english_name(m.group(1)) else m.group(0), text).strip()
    text = _ENGLISH_TAIL.sub(lambda m: "" if _is_english_name(m.group(1)) else m.group(0), text)
    return nz.name_key(text)


def exact_name(fact: CourseFact, name: str) -> bool:
    return nz.name_key(fact.name) == nz.name_key(name)


def name_matches(fact: CourseFact, name: str) -> bool:
    if exact_name(fact, name):
        return True
    loose = _loose(name)
    return bool(loose) and loose in (nz.name_key(fact.name), _loose(fact.name))


def first_id(cell: str | None) -> str | None:
    """儲存格或條列值裡的第一個課號(13 碼優先,再看 9 碼科目代號)。"""
    found = extract_course_ids(cell or "") or extract_subject_codes(cell or "")
    return found[0] if found else None


def _id_matches(fact: CourseFact, cid: str) -> bool:
    return bool(fact.course_id) and (fact.course_id == cid or (len(cid) == 9 and fact.course_id[-9:] == cid))


def _has_attrs(fact: CourseFact) -> bool:
    return (fact.teacher, fact.time, fact.credits) != (None, None, None)


def group_facts(facts: tuple[CourseFact, ...] | list[CourseFact]) -> list[Group]:
    """依 course_id 分組(沒有課號的各自一組),組內依 rank 排序,組的順序照第一次出現。"""
    groups: dict[object, list[CourseFact]] = {}
    for i, f in enumerate(facts):
        groups.setdefault(f.course_id or ("no-id", i), []).append(f)
    return [tuple(sorted(g, key=lambda f: f.rank)) for g in groups.values()]


def _known(group: Group, attr: str) -> list[object]:
    # 只看有值的事實:某個來源沒給學分,不代表任何學分都算對
    key = _KEYS[attr]
    return [k for k in (key(getattr(f, attr)) for f in group) if k is not None]


def _agrees(attr: str, written: object | None, known: object) -> bool:
    """老師只寫一部分(多位老師的課縮寫成「白仁德、朱琇妍等」)不算錯:寫的每一位都要是這門課的老師。"""
    if attr == "teacher":
        return bool(written) and written <= known  # type: ignore[operator]
    return written == known


def consistent(group: Group, fields: Fields, attr: str) -> bool:
    written = getattr(fields, attr)
    if written is None:
        return True
    known = _known(group, attr)
    w = _KEYS[attr](written)
    return not known or any(_agrees(attr, w, k) for k in known)


def _same_teacher(group: Group, fields: Fields) -> bool:
    return nz.teacher_key(fields.teacher) in _known(group, "teacher")


def _signature(group: Group) -> tuple[object, ...]:
    """課名與每個屬性的值集合;兩組相同代表核對時用哪一組結果都一樣。"""
    names = frozenset(nz.name_key(f.name) for f in group)
    return (names, *(frozenset(_known(group, attr)) for attr, _, _ in CHECKS))


def match(fields: Fields, facts: tuple[CourseFact, ...]) -> tuple[Group | None, str | None]:
    """回 (那門課的事實組, None) 或 (None, issue code)。

    有寫課號就以課號為準(課名寫錯交給 corrections 改)。課號對不到任何事實時,
    只有課名唯一對到一門有課號的課才綁上去(corrections 會把課號改成正確的值),
    否則判 unknown_course —— 不讓假課號靠課名放行。
    """
    if fields.course_id:
        by_id = [f for f in facts if _id_matches(f, fields.course_id)]
        if by_id:
            # 同 _by_name:只有課名的證據(志願序的 9 碼班次等)不能蓋過有屬性的證據
            return group_facts([f for f in by_id if _has_attrs(f)] or by_id)[0], None
        # 課名要能唯一指到一班才綁:同名多班時不能替寫錯的課號挑一班改過去
        group, code = _by_name(fields, facts, unique=True)
        if group is not None and any(f.course_id for f in group):
            return group, None
        return None, code or "unknown_course"
    return _by_name(fields, facts)


def _by_name(
    fields: Fields, facts: tuple[CourseFact, ...], unique: bool = False
) -> tuple[Group | None, str | None]:
    """沒有課號時:比課名(逐字,比不到再寬鬆),再用老師、時間縮小同名多班。

    剩下的幾班課名、時間、學分、老師都一樣時(B4 的領導與管理專題三班都是六234、同一組老師),
    用哪一班核對結果都相同,取第一班,不判 ambiguous。unique=True 時只接受唯一的一班
    (呼叫端要拿這一班的課號去改寫回覆,不能隨便挑)。
    """
    cands = [f for f in facts if nz.name_key(f.name) == nz.name_key(fields.name)]
    cands = cands or [f for f in facts if name_matches(f, fields.name)]
    if not cands:
        return None, "unknown_course"
    # 只有課名的證據(志願序等)不能蓋過有屬性的證據,否則錯的時間會被當成「無法核對」放行
    cands = [f for f in cands if _has_attrs(f)] or cands
    groups = group_facts(cands)
    for attr in ("teacher", "time"):
        if len(groups) > 1 and getattr(fields, attr) is not None:
            groups = [g for g in groups if consistent(g, fields, attr)] or groups
    if len(groups) == 1 or (not unique and len({_signature(g) for g in groups}) == 1):
        return groups[0], None
    # 先看哪幾班寫的欄位全部一致;老師可以只寫一部分,所以可能不只一班,這時老師完全相同的優先。
    # 沒有一班全部一致時,老師完全相同的班若只有一班,也能唯一指定(照舊更正其他欄位)。
    exact = [g for g in groups if all(consistent(g, fields, a) for a, _, _ in CHECKS)]
    pool = exact or groups
    if len(pool) > 1 and fields.teacher is not None:
        pool = [g for g in pool if _same_teacher(g, fields)] or pool
    if len(pool) == 1 or (exact and not unique):
        return pool[0], None
    return None, "ambiguous_course"


def corrections(group: Group, fields: Fields) -> dict[str, str]:
    """欄位名 → 證據的值,只列寫錯而且證據有值可改的欄位(含課名與課號)。"""
    out: dict[str, str] = {}
    if not any(exact_name(f, fields.name) for f in group):
        # 寬鬆比對成立(去掉了課號或英文課名)也要改成事實的課名,不讓別的寫法留在回覆裡
        out["name"] = group[0].name
    best_id = next((f.course_id for f in group if f.course_id), None)
    if fields.course_id and best_id and not any(_id_matches(f, fields.course_id) for f in group):
        out["course_id"] = best_id[-9:] if len(fields.course_id) == 9 else best_id
    for attr, key, _ in CHECKS:
        if consistent(group, fields, attr):
            continue
        value = next((getattr(f, attr) for f in group if key(getattr(f, attr)) is not None), None)
        if value is not None:
            out[attr] = nz.format_credits(value) if attr == "credits" else value
    return out


_ISSUE_CODES = (("name", "name_mismatch"), ("course_id", "course_id_mismatch"),
                *((attr, code) for attr, _, code in CHECKS))


def issue_codes(fixes: dict[str, str]) -> list[str]:
    return [code for attr, code in _ISSUE_CODES if attr in fixes]
