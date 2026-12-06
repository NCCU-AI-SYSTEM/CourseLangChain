"""政大課號格式,全後端共用一份。

- 13 碼 course_id = 4 碼學年學期(數字)+ 9 碼科目代號
- 9 碼科目代號 = 全校課程查詢與選課系統上看到的代號

科目代號不全是數字:115-1 有 133 門含大寫字母,字母可能在前 3 碼(ZU1850001)
或中間 3 碼(044M01001)。只收數字的檢查會讓這些課在聊天候選、課表面板、
志願序比對裡消失,所以凡是判斷「這是不是課號」的地方都用這裡的定義。

這些函式只看形狀,不查資料庫;合乎形狀但不存在的課號交給呼叫端回「找不到」。
"""
from __future__ import annotations

import re

SUBJECT_CODE = re.compile(r"^[0-9A-Z]{9}$")
COURSE_ID = re.compile(r"^\d{4}[0-9A-Z]{9}$")


def clean(raw: str | None) -> str:
    """去掉所有空白並轉大寫。使用者貼上的課號常夾空白,資料庫裡一律是大寫。"""
    return "".join(str(raw or "").split()).upper()


def is_course_id(value: str | None) -> bool:
    """13 碼課號。不做清理:呼叫端要接受使用者輸入時先 clean()。"""
    return bool(value) and bool(COURSE_ID.match(value))


def is_subject_code(value: str | None) -> bool:
    """9 碼科目代號。不做清理,同上。"""
    return bool(value) and bool(SUBJECT_CODE.match(value))


def subject_code(course_id: str | None) -> str:
    """13 碼課號的後 9 碼(跨學期比對同一門課用);不是 13 碼課號就回空字串。"""
    cid = clean(course_id)
    return cid[4:] if is_course_id(cid) else ""
