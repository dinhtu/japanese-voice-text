"""Pinyin -> Hanzi, the way a pinyin keyboard picks its first candidate.

The dictionary search of the Chinese app takes Hanzi or pinyin (`Wǒ xiǎng qù Yuènán`,
`wo3`, `wo ai ni`), but the pronunciation pattern, the guide, the meaning and the voice need
characters. The lexicon (app/constants/zh_pinyin_words.tsv.gz, ~133,000 words with their
corpus frequency, HSK level and readings; built by scripts/build_zh_pinyin_words.py) spells
the text in two steps:

1. Where the words start: the typed letters are cut so that the product of the pieces'
   probabilities is highest, a piece's probability being that of all words read that way
   (`yuenan` as one piece, 越南 / 月南 / ..., is likelier than `yue` + `nan`; `wo shi
   xuesheng` is wo + shi + xuesheng, not woshi + xuesheng). Each piece also costs WORD_COST,
   so a word beats characters that are each only a little more common.
2. Which word each piece is: the most frequent one, with HSK words (what learners look up)
   raised by level (`sanbu` is 散步, not 散布) and sentence-final particles preferred at the
   end (`zou ba` is 走吧).

Typed tones narrow the candidates (`mā` is 妈); a word that only fits with another tone, or
with u typed for ü (`nuer`), still counts, at a cost. 一 and 不 next to other syllables take
any tone (yi2ge4 is 一个).
"""
from __future__ import annotations

import gzip
import math
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

LEXICON = Path(__file__).resolve().parents[1] / "constants" / "zh_pinyin_words.tsv.gz"

# Tuned on everyday learner input (tests/test_chinese_pinyin.py).
WORD_COST = 1.0
HSK_BONUS = 3.0  # preference for an HSK level-1 word; level 7-9 gets 1/7 of it
TONE_MISS = 4.0
UMLAUT_MISS = 1.0
OTHER_READING_SHARE = 0.002  # 说 is read shuì about once in 500
FINAL_PARTICLE_BONUS = 2.0

_PARTICLES = frozenset("吗吧呢啊呀啦嘛了哦哈")
# Characters whose tone changes with the next syllable (yí gè, yì tiān, bú shì).
_SANDHI_CHARACTERS = frozenset("一不")
_MARKED = {"a": "āáǎà", "e": "ēéěè", "i": "īíǐì", "o": "ōóǒò", "u": "ūúǔù", "ü": "ǖǘǚǜ"}
_UNMARK = {m: base for base, marks in _MARKED.items() for m in marks}
_LETTERS = frozenset("abcdefghijklmnopqrstuvwxyzü") | frozenset(_UNMARK)
_SEPARATORS = frozenset(" \t'’·-")
_NUMBERED = re.compile(r"([a-zü" + "".join(_UNMARK) + r"]+)([0-5])(?![0-9])")


def _strip_tones(text: str) -> str:
    return "".join(_UNMARK.get(c, c) for c in text)


def _key(text: str) -> str:
    """Toneless, with ü spelled u: lǜ -> lu."""
    return _strip_tones(text).replace("ü", "u")


def _mark_syllable(letters: str, tone: int) -> str:
    """Tone mark on a or e, else on the o of ou, else on the last vowel (liú, guì)."""
    if not 1 <= tone <= 4:
        return letters
    at = next((i for i, c in enumerate(letters) if c in "ae"), -1)
    if at < 0:
        at = letters.find("ou")
    if at < 0:
        at = next((i for i in range(len(letters) - 1, -1, -1) if letters[i] in _MARKED), -1)
    if at < 0:
        return letters
    return letters[:at] + _MARKED[letters[at]][tone - 1] + letters[at + 1:]


def _numbers_to_marks(text: str) -> str | None:
    """ni3 hao3 -> nǐ hǎo, lü4 -> lǜ, ma5 -> ma, dian3r5 -> diǎnr, shī1 -> shī. None when a
    digit follows letters that are not a syllable (n1, hsk3)."""
    bad = False

    def repl(m: re.Match) -> str:
        nonlocal bad
        letters, tone = m.group(1), int(m.group(2))
        if any(c in _UNMARK for c in letters):
            return letters  # already marked: the digit repeats the mark
        if not any(c in _MARKED for c in letters):
            if letters == "r":
                return letters
            bad = True
            return m.group(0)
        return _mark_syllable(letters, tone)

    out = _NUMBERED.sub(repl, text)
    return None if bad else out


def _typed(pinyin: str) -> tuple[str, frozenset[int]] | None:
    """The typed pinyin as tone-marked letters, and where the user put separators."""
    text = unicodedata.normalize("NFC", pinyin).strip().lower()
    text = _numbers_to_marks(text.replace("u:", "ü").replace("v", "ü"))
    if text is None:
        return None
    letters, separators = [], set()
    for c in text:
        if c in _SEPARATORS:
            if letters:
                separators.add(len(letters))
        elif c in _LETTERS:
            letters.append(c)
        else:
            return None
    return ("".join(letters), frozenset(separators)) if letters else None


# One reading: (preference, probability, word, toned pinyin without spaces, syllable starts
# as a bit mask). Lists are in preference order (lowest first).
_Reading = tuple[float, float, str, str, int]


@lru_cache(maxsize=1)
def _lexicon() -> tuple[dict[str, list[_Reading]], int]:
    rows = []
    counts: dict[str, int] = {}
    with gzip.open(LEXICON, "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            word, pinyin, count, level, usual = line.rstrip("\n").split("\t")
            rows.append((word, pinyin, int(count), int(level), usual == "1"))
            counts[word] = int(count)
    total = sum(counts.values())
    table: dict[str, list[_Reading]] = {}
    longest = 0
    for word, pinyin, count, level, usual in rows:
        probability = count / total * (1.0 if usual else OTHER_READING_SHARE)
        preference = -math.log(probability)
        if usual and level:
            preference -= HSK_BONUS * (8 - min(level, 7)) / 7
        toned, starts = "", 0
        for syllable in pinyin.split(" "):
            if toned:
                starts |= 1 << len(toned)
            toned += syllable
        table.setdefault(_key(toned), []).append((preference, probability, word, toned, starts))
        longest = max(longest, len(toned))
    for readings in table.values():
        readings.sort()
    return table, longest


def _miss_cost(typed: str, at: int, reading: _Reading, whole: int) -> float:
    """0 when the reading fits the letters as typed; else what another tone or u for ü costs."""
    word, toned = reading[2], reading[3]
    any_tone = word in _SANDHI_CHARACTERS and len(toned) < whole
    tone_miss = umlaut_miss = False
    for k, r in enumerate(toned):
        t = typed[at + k]
        if t in _UNMARK and t != r and not any_tone:
            tone_miss = True
        if t in "uūúǔù" and r in "üǖǘǚǜ":
            umlaut_miss = True
    return (TONE_MISS if tone_miss else 0.0) + (UMLAUT_MISS if umlaut_miss else 0.0)


def _spell(typed: str, separators: frozenset[int]) -> str | None:
    table, longest = _lexicon()
    keys = _key(typed)
    n = len(typed)
    # best[i]: (cost, start of the last word, last word) of the cheapest spelling of typed[:i].
    best: list[tuple[float, int, str] | None] = [None] * (n + 1)
    best[0] = (0.0, 0, "")
    for i in range(n):
        if best[i] is None:
            continue
        for length in range(1, min(longest, n - i) + 1):
            readings = table.get(keys[i:i + length])
            if not readings:
                continue
            # A space or apostrophe the user typed must fall between syllables (xi'an is
            # never 先), but a word may span it: beginners type a syllable at a time.
            inner = 0
            for p in separators:
                if i < p < i + length:
                    inner |= 1 << (p - i)
            final = i > 0 and i + length == n
            # By miss cost: [probability of all fitting words, preference, word].
            groups: dict[float, list] = {}
            for reading in readings:
                if reading[4] & inner != inner:
                    continue
                group = groups.setdefault(_miss_cost(typed, i, reading, n), [0.0, math.inf, ""])
                group[0] += reading[1]
                preference = reading[0]
                if final and reading[2] in _PARTICLES:
                    preference -= FINAL_PARTICLE_BONUS
                if preference < group[1]:
                    group[1], group[2] = preference, reading[2]
            if not groups:
                continue
            piece, word = min((-math.log(g[0]) + miss, g[2]) for miss, g in groups.items())
            cost = best[i][0] + piece + WORD_COST
            if best[i + length] is None or cost < best[i + length][0]:
                best[i + length] = (cost, i, word)
    if best[n] is None:
        return None
    words, at = [], n
    while at > 0:
        _, start, word = best[at]
        words.append(word)
        at = start
    return "".join(reversed(words))


def hanzi_for_pinyin(pinyin: str) -> str | None:
    """The Hanzi spelled by this pinyin (tone marks, tone numbers or none; `v` or `u:` for ü):
    `Wǒ xiǎng qù Yuènán` -> 我想去越南. None when the text is not pinyin or no known words
    spell it."""
    typed = _typed(pinyin)
    return _spell(*typed) if typed else None
