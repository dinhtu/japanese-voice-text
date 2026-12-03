"""Builds app/constants/zh_pinyin_words.tsv.gz, the lexicon that turns pinyin into Hanzi
(app/services/chinese_pinyin.py, GET /api/pronunciation-zh/hanzi).

Sources (all MIT):
- jieba's dictionary: ~350,000 words with their frequency in a large corpus, so that names
  and words outside the textbooks are found (越南, 河内, 胡志明);
  https://github.com/fxsjy/jieba/blob/master/jieba/dict.txt
- complete-hsk-vocabulary (Yanis Zafirópulos): the HSK 2.0 1-6 / 3.0 1-9 words, their level
  (learners look up these first) and their readings, neutral tones included;
  https://github.com/drkameleon/complete-hsk-vocabulary/blob/main/complete.min.json
- pypinyin's data (phrases_dict.json, pinyin_dict.json): the reading of every other word,
  the way pypinyin reads it (a phrase with an irregular reading, else each character's
  usual reading).

Only simplified words (GB2312 characters) are kept, and jieba words seen fewer than
MIN_FREQ times (except single characters and HSK words).

Usage:
    curl -sLo jieba.txt https://raw.githubusercontent.com/fxsjy/jieba/master/jieba/dict.txt
    curl -sLo hsk.json \
      https://raw.githubusercontent.com/drkameleon/complete-hsk-vocabulary/main/complete.min.json
    python scripts/build_zh_pinyin_words.py --jieba jieba.txt --hsk hsk.json [--pypinyin-dir D]

--pypinyin-dir defaults to the installed pypinyin package (its JSON files are read, the
package is not imported).
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import re
import unicodedata
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "app" / "constants" / "zh_pinyin_words.tsv.gz"
MIN_FREQ = 5
# Frequency given to an HSK word that jieba does not list (你好吗 is not, 你好 is).
HSK_DEFAULT_FREQ = 5
HAN_ONLY = re.compile(r"^[〇㐀-䶿一-鿿]+$")
PINYIN_ONLY = re.compile(r"^[a-zāáǎàēéěèīíǐìōóǒòūúǔùüǖǘǚǜ ]+$")

# Meanings that do not make a reading the usual one: a surname, a variant spelling, a bound
# use (个 gě: "used in 自个儿"), an abbreviation, a dialect or classical sense.
WEAK_MEANING = re.compile(
    r"^(surname|(old |unofficial |archaic |ancient )?variant of|used in|see |abbr|erhua|"
    r"\(old\)|\(archaic\)|\(literary\)|\(dialect\)|old name|\(classical\)|taiwan pr)",
    re.IGNORECASE,
)
# The usual reading of common HSK words where the meaning count picks the wrong one (the
# source lists readings in no particular order and has no per-reading frequency).
MAIN_READING = {
    "了": "le", "着": "zhe", "啊": "a", "没": "méi", "吗": "ma", "啦": "la", "哪": "nǎ",
    "长": "cháng", "重": "zhòng", "雨": "yǔ", "价": "jià", "胖": "pàng", "吓": "xià",
    "趟": "tàng", "炮": "pào", "拽": "zhuài", "咳": "ké", "扛": "káng",
}
TONE_OF = {
    m: tone for tone, marks in enumerate(["āēīōūǖ", "áéíóúǘ", "ǎěǐǒǔǚ", "àèìòùǜ"], 1) for m in marks
}


def clean_pinyin(raw: str) -> str:
    """`Lu:è`, `guī ˙nu:`, `yǒujìnr5` -> `lüè`, `guī nü`, `yǒujìnr`."""
    s = unicodedata.normalize("NFC", raw).lower().replace("u:", "ü").replace("v", "ü")
    s = re.sub(r"[˙·]", " ", s)
    s = re.sub(r"([a-zü])[0-5]", r"\1", s)
    s = re.sub(r"[-'’]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def simplified(word: str) -> bool:
    try:
        word.encode("gb2312")
        return True
    except UnicodeEncodeError:
        return False


def tone_sandhi(word: str, pinyin: str) -> str | None:
    """The reading with the tone changes of 一 and 不 that speakers (and learners typing
    pinyin) use: 一 is yí before a 4th tone and yì before the others, 不 is bú before a 4th
    tone (一定 yī dìng -> yí dìng). None when nothing changes or syllables and characters do
    not line up."""
    syllables = pinyin.split(" ")
    if len(word) != len(syllables):
        return None
    out = list(syllables)
    for i in range(len(syllables) - 1):
        after = next((TONE_OF[c] for c in syllables[i + 1] if c in TONE_OF), 0)
        if word[i] == "一" and syllables[i] == "yī" and after:
            out[i] = "yí" if after == 4 else "yì"
        elif word[i] == "不" and syllables[i] == "bù" and after == 4:
            out[i] = "bú"
    return " ".join(out) if out != syllables else None


def read_hsk(path: Path) -> dict[str, tuple[int, str, list[str]]]:
    """HSK word -> (lowest level, usual reading, other readings)."""
    out = {}
    for entry in json.loads(path.read_text(encoding="utf-8")):
        word = unicodedata.normalize("NFC", str(entry.get("s", "")))
        if not HAN_ONLY.match(word):
            continue
        levels = [
            int(m.group(1)) for lv in entry.get("l", []) if (m := re.match(r"^[no](\d)$", str(lv)))
        ]
        readings: dict[str, int] = {}
        for form in entry.get("f", []):
            pinyin = clean_pinyin(str(form.get("i", {}).get("y", "")))
            if pinyin and PINYIN_ONLY.match(pinyin):
                strong = sum(1 for m in form.get("m", []) if not WEAK_MEANING.match(str(m).strip()))
                readings[pinyin] = readings.get(pinyin, 0) + strong
        if not readings:
            continue
        main = max(readings, key=lambda p: readings[p])  # the first one on a tie
        if word in MAIN_READING:
            if MAIN_READING[word] not in readings:
                raise SystemExit(f"{word} has no reading {MAIN_READING[word]}")
            main = MAIN_READING[word]
        out[word] = (min(levels) if levels else 0, main, [p for p in readings if p != main])
    return out


def pypinyin_reader(data_dir: Path):
    """pypinyin's reading of a word, from its data: the longest phrases with an irregular
    reading, else each character's usual (first) reading; and all readings of a character."""
    phrases = json.loads((data_dir / "phrases_dict.json").read_text(encoding="utf-8"))
    chars = json.loads((data_dir / "pinyin_dict.json").read_text(encoding="utf-8"))
    longest = max(len(k) for k in phrases)

    def char_readings(ch: str) -> list[str]:
        value = chars.get(str(ord(ch)))
        return [unicodedata.normalize("NFC", r) for r in value.split(",")] if value else []

    def reading(word: str) -> str | None:
        out, i = [], 0
        while i < len(word):
            for n in range(min(longest, len(word) - i), 1, -1):
                hit = phrases.get(word[i:i + n])
                if hit:
                    out += [unicodedata.normalize("NFC", s[0]) for s in hit]
                    i += n
                    break
            else:
                readings = char_readings(word[i])
                if not readings:
                    return None
                out.append(readings[0])
                i += 1
        pinyin = " ".join(out)
        return pinyin if PINYIN_ONLY.match(pinyin) else None

    return reading, char_readings


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--jieba", type=Path, required=True)
    parser.add_argument("--hsk", type=Path, required=True)
    parser.add_argument("--pypinyin-dir", type=Path)
    args = parser.parse_args()
    data_dir = args.pypinyin_dir
    if data_dir is None:
        spec = importlib.util.find_spec("pypinyin")
        if spec is None or not spec.submodule_search_locations:
            raise SystemExit("pypinyin is not installed: pass --pypinyin-dir")
        data_dir = Path(list(spec.submodule_search_locations)[0])

    hsk = read_hsk(args.hsk)
    reading, char_readings = pypinyin_reader(data_dir)

    freq: dict[str, int] = {}
    for line in args.jieba.read_text(encoding="utf-8").splitlines():
        parts = line.split(" ")
        word = parts[0]
        if len(parts) < 2 or not HAN_ONLY.match(word) or not simplified(word):
            continue
        count = int(parts[1])
        if count >= MIN_FREQ or len(word) == 1 or word in hsk:
            freq[word] = max(freq.get(word, 0), count)
    for word in hsk:
        freq.setdefault(word, HSK_DEFAULT_FREQ)

    rows: list[tuple[str, str, int, int, int]] = []
    for word, count in freq.items():
        level, hsk_main, hsk_others = hsk.get(word, (0, None, []))
        mains = [hsk_main] if hsk_main else []
        others = list(hsk_others)
        guessed = reading(word)
        if guessed and guessed not in mains:
            # A character's reading in the textbooks wins over pypinyin's first reading
            # (长 cháng, not zhǎng); a word may have both (学生 xué sheng / xué shēng).
            (others if hsk_main and len(word) == 1 else mains).append(guessed)
        if len(word) == 1:
            others += char_readings(word)
        seen: set[str] = set()
        for is_main, readings in ((1, mains), (0, others)):
            for pinyin in readings:
                for variant in (pinyin, tone_sandhi(word, pinyin)):
                    if variant and variant not in seen:
                        seen.add(variant)
                        rows.append((word, variant, count, level, is_main))

    rows.sort(key=lambda r: (-r[2], r[0], -r[4], r[1]))
    header = [
        "# Generated by scripts/build_zh_pinyin_words.py: do not edit by hand.",
        "# Sources (MIT): jieba dict.txt (c) Sun Junyi; complete-hsk-vocabulary (c) Yanis",
        "# Zafiropulos; pypinyin data (c) mozillazg.",
        "# word<TAB>pinyin (tone marks, one syllable per space)<TAB>frequency<TAB>HSK level",
        "# (0 = not an HSK word)<TAB>1 = a usual reading of the word, 0 = another reading",
    ]
    body = "\n".join(header + ["\t".join(map(str, r)) for r in rows]) + "\n"
    # mtime=0: the same sources give the same bytes.
    with gzip.GzipFile(OUT, "wb", compresslevel=9, mtime=0) as f:
        f.write(body.encode("utf-8"))
    print(f"{len(rows)} readings of {len(freq)} words -> {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
