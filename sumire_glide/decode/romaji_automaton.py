"""Unified Japanese Romaji -> Hiragana finite-state automaton (Hepburn + Kunrei).

Used inside the Romaji-to-Kana synchronized CTC beam search so that:
- Illegal consonant clusters ('kt', 'bz', 'qx', etc.) are pruned immediately.
- Hepburn ('shi', 'chi', 'tsu', 'fu', 'ji', 'sha') and Kunrei ('si', 'ti', 'tu', 'hu', 'zi', 'sya')
  both resolve to identical Hiragana states and merge via logsumexp.
- Sokuon ('っ') is triggered both by doubled consonants ('tt' -> 'っ' + pending 't')
  and via explicit beam rescue branches.
- Hatsuon ('ん') is triggered by 'nn', single 'n' before non-vowel/non-y consonants,
  and word-final single 'n' flush at EOS.
"""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

# Comprehensive Romaji -> Hiragana mapping supporting Hepburn, Kunrei, and common IME variants
ROMAJI_TO_KANA: Dict[str, str] = {
    # Vowels & choonpu
    "a": "あ", "i": "い", "u": "う", "e": "え", "o": "お", "-": "ー",
    # K
    "ka": "か", "ki": "き", "ku": "く", "ke": "け", "ko": "こ",
    "kya": "きゃ", "kyi": "きぃ", "kyu": "きゅ", "kye": "きぇ", "kyo": "きょ",
    "ca": "か", "cu": "く", "co": "こ",
    # S
    "sa": "さ", "si": "し", "shi": "し", "ci": "し", "su": "す", "se": "せ", "so": "そ",
    "sya": "しゃ", "syi": "しぃ", "syu": "しゅ", "sye": "しぇ", "syo": "しょ",
    "sha": "しゃ", "shu": "しゅ", "she": "しぇ", "sho": "しょ",
    # T
    "ta": "た", "ti": "ち", "chi": "ち", "tu": "つ", "tsu": "つ", "te": "て", "to": "と",
    "tya": "ちゃ", "tyi": "ちぃ", "tyu": "ちゅ", "tye": "ちぇ", "tyo": "ちょ",
    "cha": "ちゃ", "chu": "ちゅ", "che": "ちぇ", "cho": "ちょ",
    "cya": "ちゃ", "cyu": "ちゅ", "cye": "ちぇ", "cyo": "ちょ",
    "thi": "てぃ", "thu": "てゅ", "twu": "とぅ",
    # N
    "na": "な", "ni": "に", "nu": "ぬ", "ne": "ね", "no": "の",
    "nya": "にゃ", "nyi": "にぃ", "nyu": "にゅ", "nye": "にぇ", "nyo": "にょ",
    "nn": "ん", "xn": "ん",
    # H / F
    "ha": "は", "hi": "ひ", "hu": "ふ", "fu": "ふ", "he": "へ", "ho": "ほ",
    "hya": "ひゃ", "hyi": "ひぃ", "hyu": "ひゅ", "hye": "ひぇ", "hyo": "ひょ",
    "fa": "ふぁ", "fi": "ふぃ", "fe": "ふぇ", "fo": "ふぉ",
    "fya": "ふゃ", "fyu": "ふゅ", "fyo": "ふょ",
    # M
    "ma": "ま", "mi": "み", "mu": "む", "me": "め", "mo": "も",
    "mya": "みゃ", "myi": "みぃ", "myu": "みゅ", "mye": "みぇ", "myo": "みょ",
    # Y
    "ya": "や", "yu": "ゆ", "yo": "よ",
    # R
    "ra": "ら", "ri": "り", "ru": "る", "re": "れ", "ro": "ろ",
    "rya": "りゃ", "ryi": "りぃ", "ryu": "りゅ", "rye": "りぇ", "ryo": "りょ",
    # W
    "wa": "わ", "wi": "うぃ", "we": "うぇ", "wo": "を", "wha": "うぁ", "whi": "うぃ", "whe": "うぇ", "who": "うぉ",
    # G
    "ga": "が", "gi": "ぎ", "gu": "ぐ", "ge": "げ", "go": "ご",
    "gya": "ぎゃ", "gyi": "ぎぃ", "gyu": "ぎゅ", "gye": "ぎぇ", "gyo": "ぎょ",
    # Z / J
    "za": "ざ", "zi": "じ", "ji": "じ", "zu": "ず", "ze": "ぜ", "zo": "ぞ",
    "zya": "じゃ", "zyi": "じぃ", "zyu": "じゅ", "zye": "じぇ", "zyo": "じょ",
    "ja": "じゃ", "ju": "じゅ", "je": "じぇ", "jo": "じょ",
    "jya": "じゃ", "jyi": "じぃ", "jyu": "じゅ", "jye": "じぇ", "jyo": "じょ",
    # D
    "da": "だ", "di": "ぢ", "du": "づ", "de": "で", "do": "ど",
    "dya": "ぢゃ", "dyu": "ぢゅ", "dyo": "ぢょ",
    "dhi": "でぃ", "dhu": "でゅ", "dwu": "どぅ",
    # B
    "ba": "ば", "bi": "び", "bu": "ぶ", "be": "べ", "bo": "ぼ",
    "bya": "びゃ", "byi": "びぃ", "byu": "びゅ", "bye": "びぇ", "byo": "びょ",
    # P
    "pa": "ぱ", "pi": "ぴ", "pu": "ぷ", "pe": "ぺ", "po": "ぽ",
    "pya": "ぴゃ", "pyi": "ぴぃ", "pyu": "ぴゅ", "pye": "ぴぇ", "pyo": "ぴょ",
    # V
    "va": "ゔぁ", "vi": "ゔぃ", "vu": "ゔ", "ve": "ゔぇ", "vo": "ゔぉ",
    # Q
    "qa": "くぁ", "qi": "くぃ", "qu": "く", "qe": "くぇ", "qo": "くぉ",
    # Small kana (l- and x- prefixes)
    "la": "ぁ", "li": "ぃ", "lu": "ぅ", "le": "ぇ", "lo": "ぉ",
    "xa": "ぁ", "xi": "ぃ", "xu": "ぅ", "xe": "ぇ", "xo": "ぉ",
    "lya": "ゃ", "lyu": "ゅ", "lyo": "ょ", "xya": "ゃ", "xyu": "ゅ", "xyo": "ょ",
    "ltu": "っ", "ltsu": "っ", "xtu": "っ", "xtsu": "っ", "lwa": "ゎ", "xwa": "ゎ",
}

# Precompute all valid strict prefixes of ROMAJI_TO_KANA keys
VALID_PREFIXES: Set[str] = {""}
for _k in ROMAJI_TO_KANA:
    for _i in range(1, len(_k)):
        VALID_PREFIXES.add(_k[:_i])

# Consonants that can double to produce sokuon ('っ')
SOKUON_CONSONANTS: Set[str] = set("kstnhmyrwgzdbpfjcvq") - {"n"}
_VOWELS_OR_Y = set("aiueoy")


def step_romaji(pending: str, ch: str) -> List[Tuple[str, str]]:
    """Advance Romaji-to-Kana automaton by 1 ASCII char.

    Returns a list of valid (emitted_hiragana, new_pending) transitions.
    Empty list means the transition is phonotactically illegal and should be pruned.
    """
    buf = pending + ch

    # 1. Exact kana match (e.g., 'ka' -> ('か', ''), 'nn' -> ('ん', ''))
    if buf in ROMAJI_TO_KANA:
        return [(ROMAJI_TO_KANA[buf], "")]

    # 2. Valid prefix waiting for more characters (e.g., 's', 'sh', 'ts')
    if buf in VALID_PREFIXES:
        return [("", buf)]

    # 3. Single 'n' followed by non-vowel / non-y / non-n -> emit 'ん' and step ch fresh
    if pending == "n" and ch not in _VOWELS_OR_Y and ch != "n":
        sub = step_romaji("", ch)
        return [("ん" + emit, nxt) for emit, nxt in sub]

    # 4. Doubled consonant -> emit 'っ' and keep single consonant pending (e.g., 'tt' -> ('っ', 't'))
    if len(pending) == 1 and pending == ch and ch in SOKUON_CONSONANTS:
        return [("っ", ch)]

    # 5. 'tc' -> 'っ' + 'c' (common Hepburn 'tchi' e.g. 'matcha', 'kocchi')
    if pending == "t" and ch == "c":
        return [("っ", "c")]

    # Otherwise phonotactically illegal in Japanese Romaji -> prune!
    return []


def flush_romaji_eos(pending: str) -> List[Tuple[str, float]]:
    """Flush remaining pending Romaji buffer at end of swipe.

    Returns list of (emitted_hiragana, eos_penalty).
    """
    if pending == "":
        return [("", 0.0)]
    if pending == "n":
        # iOS-style word-final single 'n' -> 'ん' with minimal penalty
        return [("ん", -0.15)]
    # Any other dangling consonant is invalid / heavily penalized
    return []
