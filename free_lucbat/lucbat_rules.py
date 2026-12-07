"""Vietnamese Lục Bát prosody rules: syllable counting, Bằng/Trắc tones, and rhyme checking.

Used both for filtering clean training/dev pairs from `truongpdd/vietnamese_poetry`
and for deterministic, objective scoring in `free_lucbat/bench_lucbat.py`.
"""
from __future__ import annotations

import re
import unicodedata

# Tone mapping: each Vietnamese vowel character -> (toneless_vowel, tone_class)
# tone_class in {"ngang", "huyen", "trac"}
_TONE_GROUPS = [
    ("a", "à", "áảãạ"),
    ("ă", "ằ", "ắẳẵặ"),
    ("â", "ầ", "ấẩẫậ"),
    ("e", "è", "éẻẽẹ"),
    ("ê", "ề", "ếểễệ"),
    ("i", "ì", "íỉĩị"),
    ("o", "ò", "óỏõọ"),
    ("ô", "ồ", "ốổỗộ"),
    ("ơ", "ờ", "ớởỡợ"),
    ("u", "ù", "úủũụ"),
    ("ư", "ừ", "ứửữự"),
    ("y", "ỳ", "ýỷỹỵ"),
]

CHAR_TO_BASE: dict[str, str] = {}
CHAR_TO_TONE: dict[str, str] = {}
VOWELS = set()

for _base, _huyen, _tracs in _TONE_GROUPS:
    VOWELS.add(_base)
    CHAR_TO_BASE[_base] = _base
    CHAR_TO_TONE[_base] = "ngang"
    CHAR_TO_BASE[_huyen] = _base
    CHAR_TO_TONE[_huyen] = "huyen"
    for _c in _tracs:
        CHAR_TO_BASE[_c] = _base
        CHAR_TO_TONE[_c] = "trac"

# Initial consonant clusters ordered longest-first (excluding special cases `gi` and `qu`)
_INITIALS = ("ngh", "ng", "nh", "ch", "gh", "kh", "ph", "th", "tr",
             "b", "c", "d", "đ", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "x")

# Regex for a valid Vietnamese alphabetic syllable (no digits, no punctuation inside)
_VI_CHARS = "".join(CHAR_TO_BASE.keys()) + "bcdfghklmnpqrstvwxzđ"
_SYLLABLE_RE = re.compile(rf"^[{_VI_CHARS}]+$")
_STRIP_PUNCT_RE = re.compile(r'^[\s"\'“”‘’.,!?;:…\-–—()\[\]{}«»]+|[\s"\'“”‘’.,!?;:…\-–—()\[\]{}«»]+$')


def normalize_word(word: str) -> str:
    w = unicodedata.normalize("NFC", word.strip()).lower()
    w = _STRIP_PUNCT_RE.sub("", w)
    return w


def is_valid_vi_word(word: str) -> bool:
    w = normalize_word(word)
    if not w or not _SYLLABLE_RE.match(w):
        return False
    # Must contain at least one Vietnamese vowel
    return any(ch in CHAR_TO_BASE for ch in w)


def tokenize_line(line: str) -> list[str]:
    """Split a poetry line into cleaned Vietnamese syllables."""
    raw_tokens = re.split(r"[\s/]+", unicodedata.normalize("NFC", line.strip()))
    out = []
    for tok in raw_tokens:
        w = normalize_word(tok)
        if w:
            out.append(w)
    return out


def strip_tone(word: str) -> tuple[str, str]:
    """Return (toneless_word, tone) where tone is 'ngang', 'huyen', or 'trac'."""
    w = normalize_word(word)
    tone = "ngang"
    chars = []
    for ch in w:
        if ch in CHAR_TO_BASE:
            chars.append(CHAR_TO_BASE[ch])
            t = CHAR_TO_TONE[ch]
            if t != "ngang":
                tone = t
        else:
            chars.append(ch)
    return "".join(chars), tone


def is_bang(tone: str) -> bool:
    return tone in ("ngang", "huyen")


def extract_rhyme_core(word: str) -> str:
    """Extract the Vietnamese rhyme core (nucleus + coda, with /w/ glide stripped for standard rhyming).

    Examples:
      hương -> ương, sương -> ương
      hoa -> a, qua -> a, xa -> a  (medial /w/ glide stripped)
      mùa -> ua, chùa -> ua        (diphthong ua preserved, != a)
      xuân -> ân, quân -> ân, thân -> ân
      quê -> ê, về -> ê
      tuy -> i, đi -> i, kỳ -> i
      vui -> ui, núi -> ui         (ui preserved, != i)
      giêng -> iêng, riêng -> iêng
      gì -> i, gìn -> in
      tay -> ay, tai -> ai         (distinct)
    """
    base, _ = strip_tone(word)
    if not base:
        return ""

    # 1. Strip initial consonant (âm đầu) and labial glide (/w/) after q
    if base.startswith("qu") and len(base) > 2:
        # After q, 'u' is always the labial glide /w/
        van = base[2:]
    elif base.startswith("giê"):
        # Orthographic merge of gi + iê (e.g., giêng -> iêng, giết -> iêt)
        van = "iê" + base[3:]
    elif base.startswith("gi") and len(base) > 2 and base[2] in VOWELS:
        # gi is initial before another vowel (e.g., gia -> a, giờ -> ơ, giữ -> ư)
        van = base[2:]
    else:
        van = base
        for ini in _INITIALS:
            if base.startswith(ini) and len(base) > len(ini):
                van = base[len(ini):]
                break

    # 2. Strip optional medial glide /w/ (âm đệm):
    #    - 'o' before a, ă, e (hoa -> a, hoàng -> ang, khoẻ -> e)
    #    - 'u' before â, ê, y, ơ (xuân -> ân, huê -> ê, tuy -> y, khuyên -> yên, thuở -> ơ)
    if len(van) >= 2:
        if van[0] == "o" and van[1] in ("a", "ă", "e"):
            van = van[1:]
        elif van[0] == "u" and van[1] in ("â", "ê", "y", "ơ"):
            van = van[1:]

    # 3. Normalize orthographic i/y equivalences in nucleus (without merging ay/ây with ai)
    if van.startswith("yê"):
        van = "iê" + van[2:]
    elif van == "y":
        van = "i"
    elif van.startswith("y") and len(van) >= 2 and van[1] not in VOWELS:
        # e.g., uynh -> ynh -> inh, uyt -> yt -> it
        van = "i" + van[1:]

    return van


def rhymes_match(w1: str, w2: str, allow_same_word: bool = False) -> bool:
    """Check whether two Vietnamese syllables rhyme (standard lục bát vần chính / bán chính)."""
    n1, n2 = normalize_word(w1), normalize_word(w2)
    if not n1 or not n2:
        return False
    if not allow_same_word and n1 == n2:
        return False
    r1, r2 = extract_rhyme_core(n1), extract_rhyme_core(n2)
    return bool(r1) and r1 == r2


def check_luc_tones(words: list[str]) -> bool:
    """Standard Lục (6-syllable) tone check: pos 2 = Bằng, pos 4 = Trắc, pos 6 = Bằng."""
    if len(words) != 6:
        return False
    t2 = strip_tone(words[1])[1]
    t4 = strip_tone(words[3])[1]
    t6 = strip_tone(words[5])[1]
    return is_bang(t2) and (not is_bang(t4)) and is_bang(t6)


def check_bat_tones(words: list[str]) -> bool:
    """Standard Bát (8-syllable) tone check:
    pos 2 = Bằng, pos 4 = Trắc, pos 6 = Bằng, pos 8 = Bằng, AND pos 6 != pos 8 (ngang vs huyền).
    """
    if len(words) != 8:
        return False
    t2 = strip_tone(words[1])[1]
    t4 = strip_tone(words[3])[1]
    t6 = strip_tone(words[5])[1]
    t8 = strip_tone(words[7])[1]
    return is_bang(t2) and (not is_bang(t4)) and is_bang(t6) and is_bang(t8) and (t6 != t8)


def extract_poetry_lines(text: str) -> list[str]:
    """Extract non-empty lines from model reply (strip optional fenced code block wrapper if any)."""
    s = unicodedata.normalize("NFC", str(text or "")).strip()
    m = re.fullmatch(r"```(?:\w+)?\s*(.*?)\s*```", s, flags=re.S)
    if m:
        s = m.group(1).strip()
    return [ln.strip() for ln in s.splitlines() if ln.strip()]


def evaluate_lucbat_continuation(prompt_lines: list[str], reply_text: str) -> dict:
    """Score a 2-line lục bát continuation against the 2-line lục bát prompt.

    Criteria (each worth 0.25; score == 1.0 iff all 4 pass):
      1. format_6_8: exactly 2 lines, valid Vietnamese syllables (6 words then 8 words),
         and not copying either prompt line.
      2. rhyme_link: prompt Bát word 8 rhymes with reply Lục word 6 (not identical word).
      3. rhyme_inner: reply Lục word 6 rhymes with reply Bát word 6 (not identical word).
      4. tone_law: reply Lục satisfies 2-B, 4-T, 6-B AND reply Bát satisfies 2-B, 4-T, 6-B, 8-B, t6 != t8.
    """
    p_bat = tokenize_line(prompt_lines[1]) if len(prompt_lines) >= 2 else []
    p_norms = {" ".join(tokenize_line(ln)) for ln in prompt_lines}

    lines = extract_poetry_lines(reply_text)
    if len(lines) != 2:
        return {"score": 0.0, "format_6_8": False, "rhyme_link": False,
                "rhyme_inner": False, "tone_law": False, "reason": f"expected 2 lines, got {len(lines)}"}

    luc = tokenize_line(lines[0])
    bat = tokenize_line(lines[1])

    all_valid_words = all(is_valid_vi_word(w) for w in luc + bat)
    copied = (" ".join(luc) in p_norms) or (" ".join(bat) in p_norms) or (" ".join(luc) == " ".join(bat))
    format_ok = (len(luc) == 6 and len(bat) == 8 and all_valid_words and not copied)

    rhyme_link = (len(p_bat) == 8 and len(luc) == 6 and rhymes_match(p_bat[7], luc[5]))
    rhyme_inner = (len(luc) == 6 and len(bat) == 8 and rhymes_match(luc[5], bat[5]))
    tone_ok = check_luc_tones(luc) and check_bat_tones(bat)

    # Strict: if copied input or invalid non-Vietnamese words, cap score at 0
    if not all_valid_words or copied:
        return {"score": 0.0, "format_6_8": False, "rhyme_link": False,
                "rhyme_inner": False, "tone_law": False, "reason": "copied or non-Vietnamese tokens"}

    score = 0.25 * (int(format_ok) + int(rhyme_link) + int(rhyme_inner) + int(tone_ok))
    return {
        "score": score,
        "format_6_8": format_ok,
        "rhyme_link": rhyme_link,
        "rhyme_inner": rhyme_inner,
        "tone_law": tone_ok,
    }
