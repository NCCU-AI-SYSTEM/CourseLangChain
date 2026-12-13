"""Build data/zh_tw/simplified_only.tsv, the character table behind harness/zh_tw.py.

    uv run python scripts/gen_zh_tw_table.py --opencc-dir <dir with STCharacters.txt, TSCharacters.txt, TWVariants.txt> \
        --unihan-mappings <Unihan_OtherMappings.txt> [--keep-corpus <utf8 text file> ...]

Development-time only; the app reads the committed .tsv and never imports OpenCC.

Sources: OpenCC data/dictionary/STCharacters.txt, TSCharacters.txt and TWVariants.txt (https://github.com/BYVoid/OpenCC,
Apache License 2.0, copy in data/zh_tw/OPENCC_LICENSE); Unicode Unihan_OtherMappings.txt, field kBigFive
(https://www.unicode.org/Public/UCD/latest/ucd/Unihan.zip, Unicode License v3), used only to exclude characters.

A character goes into the table only when all of these hold:
  1. It is a single-character key of STCharacters.
  2. It is not a legal traditional character: it is not itself a target in STCharacters and not a key of
     TSCharacters. This keeps characters such as 台 里 后 干 面 只 万 云 out.
  3. It is not in Big5 (Unihan kBigFive). Big5 is the Taiwan standard set; 峰 床 群 秘 are in it, so they
     are left alone even though OpenCC treats them as simplified forms. BIG5_BUT_SIMPLIFIED lists characters
     that are in Big5 only as rare variants and are simplified in practice (机 网 体 与 ...); they are
     converted unless rule 5 applies.
  4. The target is mapped through TWVariants.txt (OpenCC's s2t gives 爲 衆 麪 啓; Taiwan uses 為 眾 麵 啟) and
     must be in Big5, otherwise the row is dropped. The character needs exactly one traditional target, or be in MULTI_TARGET below with a chosen target.
     Characters with several targets and no entry there (发 复 尽 并 历 ...) stay unconverted: the right
     target depends on the word, and this module converts one character at a time.
  5. It does not occur in any --keep-corpus file (course names, teacher names, units from the release).
SIMPLIFIED_IN_PRACTICE adds 么 and 万 back (rule 2 would drop them); rule 5 still applies to them.
"""
from __future__ import annotations

import argparse
from pathlib import Path

# 在 Big5 裡只是罕用異體字,實際上是簡體字;沒出現在課名、人名時照轉。
BIG5_BUT_SIMPLIFIED = set("机构气离网蚕触赶洁惊怀庄异听吨体与优儿圣宁岭")
# 規則外一律保留:合法繁體字,OpenCC 卻當成簡體
ALWAYS_KEEP = set("咤")
# 目標字不對(日本字或罕用字),不轉
NEVER_CONVERT = set("麺")

# 有多個繁體對應、但某一個在課程與一般語境裡明顯佔多數的字。其餘多對應的字不轉。
MULTI_TARGET = {
    "个": "個", "当": "當", "团": "團", "别": "別", "录": "錄", "径": "徑", "恶": "惡", "术": "術",
    "参": "參", "尝": "嘗", "宁": "寧", "须": "須", "获": "獲", "证": "證", "药": "藥", "针": "針",
    "链": "鏈", "迹": "跡", "鉴": "鑑", "荡": "蕩", "坛": "壇", "叹": "嘆", "哗": "嘩", "勋": "勳",
    "艳": "豔", "炼": "煉", "枪": "槍", "摆": "擺", "毁": "毀", "烟": "煙", "苏": "蘇", "荫": "蔭",
    "闲": "閒", "饥": "飢", "凄": "淒", "签": "簽", "钟": "鐘", "历": "歷",
}


def _big5(unihan_mappings: Path) -> set[str]:
    chars = set()
    for line in unihan_mappings.read_text(encoding="utf8").splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and parts[1] == "kBigFive":
            chars.add(chr(int(parts[0][2:], 16)))
    return chars


# OpenCC 把這些當成繁體字(么 是 幺 的異體,万 是 萬 的異體),但在簡體答案裡幾乎都是 什么、万(一萬)。
# 刻意不受規則 2、3 約束,仍受規則 5:課名、人名裡出現過就不轉。
SIMPLIFIED_IN_PRACTICE = {"么": "麼", "万": "萬"}


def _read(path: Path) -> dict[str, list[str]]:
    table: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf8").splitlines():
        if not line or line.startswith("#"):
            continue
        key, values = line.split("\t")
        table[key] = values.split(" ")
    return table


def build(opencc_dir: Path, keep: set[str], big5: set[str]) -> dict[str, str]:
    st = _read(opencc_dir / "STCharacters.txt")
    ts = _read(opencc_dir / "TSCharacters.txt")
    tw = {k: v[0] for k, v in _read(opencc_dir / "TWVariants.txt").items()}
    st = {k: [tw.get(t, t) for t in v] for k, v in st.items()}
    traditional = set(ts) | {c for values in st.values() for c in values}
    out: dict[str, str] = {}
    for simp, targets in st.items():
        if len(simp) != 1 or simp in ALWAYS_KEEP or simp in NEVER_CONVERT or simp in keep:
            continue
        if simp in traditional or (simp in big5 and simp not in BIG5_BUT_SIMPLIFIED):
            continue
        targets = [t for t in targets if t != simp]
        if len(targets) == 1 and len(targets[0]) == 1:
            out[simp] = targets[0]
        elif simp in MULTI_TARGET and MULTI_TARGET[simp] in targets:
            out[simp] = MULTI_TARGET[simp]
    out = {s: t for s, t in out.items() if t in big5}
    for simp, trad in SIMPLIFIED_IN_PRACTICE.items():
        if simp not in keep:
            out[simp] = trad   # deliberate exception to rules 2 and 3
    return dict(sorted(out.items()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--opencc-dir", type=Path, required=True)
    ap.add_argument("--unihan-mappings", type=Path, required=True)
    ap.add_argument("--keep-corpus", type=Path, action="append", default=[])
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "data/zh_tw/simplified_only.tsv")
    args = ap.parse_args()
    keep = {c for p in args.keep_corpus for c in p.read_text(encoding="utf8")}
    table = build(args.opencc_dir, keep, _big5(args.unihan_mappings))
    header = (
        "# Simplified-only characters -> traditional. Generated by scripts/gen_zh_tw_table.py.\n"
        "# Sources: OpenCC STCharacters.txt / TSCharacters.txt (Apache-2.0, see OPENCC_LICENSE);\n"
        "# Unihan kBigFive (Unicode License v3) only to exclude Big5 characters.\n"
        "# Versions: OpenCC commit 4a864b33bb70ebd3254a05e332e8a8c64d3895b5, Unihan from Unicode 18.0.0.\n"
        "# Also excluded: every character of the 115-1 and 114-2 course, teacher and unit names.\n"
    )
    args.out.write_text(header + "".join(f"{s}\t{t}\n" for s, t in table.items()), encoding="utf8")
    print(f"{len(table)} characters -> {args.out}")


if __name__ == "__main__":
    main()
