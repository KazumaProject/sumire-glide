"""Stochastic Japanese Hiragana -> Romaji expander for glide typing training.

Covers real-world Japanese QWERTY typing variations:
- Hepburn (shi, chi, tsu, fu, ji, sha, cha, ja) vs Kunrei (si, ti, tu, hu, zi, sya, tya, zya)
- Mixed styles within the same word
- Hatsuon ('ん'): single 'n' before non-vowel/non-y consonants, 'nn' before vowels/y,
  and iOS-style single 'n' vs 'nn' at word end (e.g., 'nihon' vs 'nihonn')
- Sokuon ('っ'): doubled next consonant (trajectory generator decides loop vs dwell vs pass-through)
- Choonpu ('ー'): '-', doubled vowel, or omitted depending on layout/style
- Small kana ('ぁ'..'ょ'): 'l' vs 'x' prefixes
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

# Each Hiragana mora (longest-match first) -> list of (romaji, hepburn_weight, kunrei_weight)
MORA_TABLE: Dict[str, List[Tuple[str, float, float]]] = {
    # 2-char palatalized / foreign compounds (Youon)
    "きゃ": [("kya", 1.0, 1.0)],
    "きゅ": [("kyu", 1.0, 1.0)],
    "きょ": [("kyo", 1.0, 1.0)],
    "しゃ": [("sha", 0.72, 0.15), ("sya", 0.28, 0.85)],
    "しゅ": [("shu", 0.72, 0.15), ("syu", 0.28, 0.85)],
    "しょ": [("sho", 0.72, 0.15), ("syo", 0.28, 0.85)],
    "しぇ": [("she", 0.75, 0.25), ("sye", 0.25, 0.75)],
    "ちゃ": [("cha", 0.70, 0.10), ("tya", 0.25, 0.85), ("cya", 0.05, 0.05)],
    "ちゅ": [("chu", 0.70, 0.10), ("tyu", 0.25, 0.85), ("cyu", 0.05, 0.05)],
    "ちょ": [("cho", 0.70, 0.10), ("tyo", 0.25, 0.85), ("cyo", 0.05, 0.05)],
    "ちぇ": [("che", 0.75, 0.20), ("tye", 0.25, 0.80)],
    "にゃ": [("nya", 1.0, 1.0)],
    "にゅ": [("nyu", 1.0, 1.0)],
    "にょ": [("nyo", 1.0, 1.0)],
    "ひゃ": [("hya", 1.0, 1.0)],
    "ひゅ": [("hyu", 1.0, 1.0)],
    "ひょ": [("hyo", 1.0, 1.0)],
    "みゃ": [("mya", 1.0, 1.0)],
    "みゅ": [("myu", 1.0, 1.0)],
    "みょ": [("myo", 1.0, 1.0)],
    "りゃ": [("rya", 1.0, 1.0)],
    "りゅ": [("ryu", 1.0, 1.0)],
    "りょ": [("ryo", 1.0, 1.0)],
    "ぎゃ": [("gya", 1.0, 1.0)],
    "ぎゅ": [("gyu", 1.0, 1.0)],
    "ぎょ": [("gyo", 1.0, 1.0)],
    "じゃ": [("ja", 0.65, 0.15), ("zya", 0.25, 0.75), ("jya", 0.10, 0.10)],
    "じゅ": [("ju", 0.65, 0.15), ("zyu", 0.25, 0.75), ("jyu", 0.10, 0.10)],
    "じょ": [("jo", 0.65, 0.15), ("zyo", 0.25, 0.75), ("jyo", 0.10, 0.10)],
    "じぇ": [("je", 0.70, 0.20), ("zye", 0.30, 0.80)],
    "びゃ": [("bya", 1.0, 1.0)],
    "びゅ": [("byu", 1.0, 1.0)],
    "びょ": [("byo", 1.0, 1.0)],
    "ぴゃ": [("pya", 1.0, 1.0)],
    "ぴゅ": [("pyu", 1.0, 1.0)],
    "ぴょ": [("pyo", 1.0, 1.0)],
    "ふぁ": [("fa", 0.90, 0.85), ("fua", 0.10, 0.15)],
    "ふぃ": [("fi", 0.90, 0.85), ("fui", 0.10, 0.15)],
    "ふぇ": [("fe", 0.90, 0.85), ("fue", 0.10, 0.15)],
    "ふぉ": [("fo", 0.90, 0.85), ("fuo", 0.10, 0.15)],
    "てぃ": [("thi", 0.65, 0.50), ("teli", 0.20, 0.25), ("texi", 0.15, 0.25)],
    "でぃ": [("dhi", 0.65, 0.50), ("deli", 0.20, 0.25), ("dexi", 0.15, 0.25)],
    "うぃ": [("wi", 0.70, 0.65), ("uli", 0.15, 0.20), ("uxi", 0.15, 0.15)],
    "うぇ": [("we", 0.70, 0.65), ("ule", 0.15, 0.20), ("uxe", 0.15, 0.15)],
    "うぉ": [("who", 0.40, 0.40), ("ulo", 0.30, 0.30), ("uxo", 0.30, 0.30)],
    "ゔぁ": [("va", 1.0, 1.0)],
    "ゔぃ": [("vi", 1.0, 1.0)],
    "ゔぇ": [("ve", 1.0, 1.0)],
    "ゔぉ": [("vo", 1.0, 1.0)],
    # Basic gojuon
    "あ": [("a", 1.0, 1.0)],
    "い": [("i", 1.0, 1.0)],
    "う": [("u", 1.0, 1.0)],
    "え": [("e", 1.0, 1.0)],
    "お": [("o", 1.0, 1.0)],
    "か": [("ka", 1.0, 1.0)],
    "き": [("ki", 1.0, 1.0)],
    "く": [("ku", 1.0, 1.0)],
    "け": [("ke", 1.0, 1.0)],
    "こ": [("ko", 1.0, 1.0)],
    "さ": [("sa", 1.0, 1.0)],
    "し": [("shi", 0.72, 0.10), ("si", 0.28, 0.90)],
    "す": [("su", 1.0, 1.0)],
    "せ": [("se", 1.0, 1.0)],
    "そ": [("so", 1.0, 1.0)],
    "た": [("ta", 1.0, 1.0)],
    "ち": [("chi", 0.72, 0.10), ("ti", 0.28, 0.90)],
    "つ": [("tsu", 0.72, 0.10), ("tu", 0.28, 0.90)],
    "て": [("te", 1.0, 1.0)],
    "と": [("to", 1.0, 1.0)],
    "な": [("na", 1.0, 1.0)],
    "に": [("ni", 1.0, 1.0)],
    "ぬ": [("nu", 1.0, 1.0)],
    "ね": [("ne", 1.0, 1.0)],
    "の": [("no", 1.0, 1.0)],
    "は": [("ha", 1.0, 1.0)],
    "ひ": [("hi", 1.0, 1.0)],
    "ふ": [("fu", 0.75, 0.15), ("hu", 0.25, 0.85)],
    "へ": [("he", 1.0, 1.0)],
    "ほ": [("ho", 1.0, 1.0)],
    "ま": [("ma", 1.0, 1.0)],
    "み": [("mi", 1.0, 1.0)],
    "む": [("mu", 1.0, 1.0)],
    "め": [("me", 1.0, 1.0)],
    "も": [("mo", 1.0, 1.0)],
    "や": [("ya", 1.0, 1.0)],
    "ゆ": [("yu", 1.0, 1.0)],
    "よ": [("yo", 1.0, 1.0)],
    "ら": [("ra", 1.0, 1.0)],
    "り": [("ri", 1.0, 1.0)],
    "る": [("ru", 1.0, 1.0)],
    "れ": [("re", 1.0, 1.0)],
    "ろ": [("ro", 1.0, 1.0)],
    "わ": [("wa", 1.0, 1.0)],
    "を": [("wo", 1.0, 1.0)],
    "が": [("ga", 1.0, 1.0)],
    "ぎ": [("gi", 1.0, 1.0)],
    "ぐ": [("gu", 1.0, 1.0)],
    "げ": [("ge", 1.0, 1.0)],
    "ご": [("go", 1.0, 1.0)],
    "ざ": [("za", 1.0, 1.0)],
    "じ": [("ji", 0.75, 0.15), ("zi", 0.25, 0.85)],
    "ず": [("zu", 1.0, 1.0)],
    "ぜ": [("ze", 1.0, 1.0)],
    "ぞ": [("zo", 1.0, 1.0)],
    "だ": [("da", 1.0, 1.0)],
    "ぢ": [("di", 0.90, 0.90), ("zi", 0.10, 0.10)],
    "づ": [("du", 0.90, 0.90), ("zu", 0.10, 0.10)],
    "で": [("de", 1.0, 1.0)],
    "ど": [("do", 1.0, 1.0)],
    "ば": [("ba", 1.0, 1.0)],
    "び": [("bi", 1.0, 1.0)],
    "ぶ": [("bu", 1.0, 1.0)],
    "べ": [("be", 1.0, 1.0)],
    "ぼ": [("bo", 1.0, 1.0)],
    "ぱ": [("pa", 1.0, 1.0)],
    "ぴ": [("pi", 1.0, 1.0)],
    "ぷ": [("pu", 1.0, 1.0)],
    "ぺ": [("pe", 1.0, 1.0)],
    "ぽ": [("po", 1.0, 1.0)],
    "ゔ": [("vu", 1.0, 1.0)],
    # Standalone small kana
    "ぁ": [("la", 0.5, 0.5), ("xa", 0.5, 0.5)],
    "ぃ": [("li", 0.5, 0.5), ("xi", 0.5, 0.5)],
    "ぅ": [("lu", 0.5, 0.5), ("xu", 0.5, 0.5)],
    "ぇ": [("le", 0.5, 0.5), ("xe", 0.5, 0.5)],
    "ぉ": [("lo", 0.5, 0.5), ("xo", 0.5, 0.5)],
    "ゃ": [("lya", 0.5, 0.5), ("xya", 0.5, 0.5)],
    "ゅ": [("lyu", 0.5, 0.5), ("xyu", 0.5, 0.5)],
    "ょ": [("lyo", 0.5, 0.5), ("xyo", 0.5, 0.5)],
    "っ": [("ltu", 0.4, 0.4), ("xtu", 0.4, 0.4), ("ltsu", 0.2, 0.2)],
}

_VOWEL_CHARS = set("aiueo")
_N_BLOCK_NEXT = set("aiueony")
_LAST_VOWEL_FOR_CHOONPU: Dict[str, str] = {
    "a": "a",
    "i": "i",
    "u": "u",
    "e": "e",
    "o": "o",
}


def katakana_to_hiragana(text: str) -> str:
    """Convert Katakana characters (ァ-ヶ) to Hiragana (ぁ-ゖ), preserving 'ー'."""
    out: List[str] = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def is_valid_hiragana_reading(text: str) -> bool:
    """Return True if text consists solely of Hiragana and choonpu ('ー')."""
    if not text:
        return False
    for ch in text:
        code = ord(ch)
        if not ((0x3041 <= code <= 0x3096) or ch == "ー"):
            return False
    return True


@dataclass
class RomajiExpandConfig:
    hepburn_prob: float = 0.70
    kunrei_prob: float = 0.25
    # Remaining 0.05 = per-mora random mix
    final_single_n_prob: float = 0.65
    mid_consonant_single_n_prob: float = 0.80
    mid_vowel_y_nn_prob: float = 0.88
    hyphen_key_available: bool = True


def _pick_mora_romaji(
    mora: str,
    style: str,
    rng: np.random.Generator,
) -> str:
    options = MORA_TABLE[mora]
    if len(options) == 1:
        return options[0][0]
    if style == "hepburn":
        weights = np.array([o[1] for o in options], dtype=np.float64)
    elif style == "kunrei":
        weights = np.array([o[2] for o in options], dtype=np.float64)
    else:
        weights = np.array([(o[1] + o[2]) * 0.5 for o in options], dtype=np.float64)
    weights = weights / weights.sum()
    idx = int(rng.choice(len(options), p=weights))
    return options[idx][0]


def expand_hiragana_to_romaji(
    hiragana: str,
    rng: Optional[np.random.Generator] = None,
    cfg: Optional[RomajiExpandConfig] = None,
) -> str:
    """Stochastically expand a Hiragana string into a realistic QWERTY Romaji spelling."""
    rng = rng or np.random.default_rng()
    cfg = cfg or RomajiExpandConfig()
    hira = katakana_to_hiragana(hiragana)

    r = rng.random()
    if r < cfg.hepburn_prob:
        style = "hepburn"
    elif r < cfg.hepburn_prob + cfg.kunrei_prob:
        style = "kunrei"
    else:
        style = "mixed"

    # First tokenize into mora units (handling っ, ん, ー explicitly)
    tokens: List[str] = []
    i = 0
    n = len(hira)
    while i < n:
        if i + 2 <= n and hira[i : i + 2] in MORA_TABLE:
            tokens.append(hira[i : i + 2])
            i += 2
        else:
            tokens.append(hira[i])
            i += 1

    # Convert non-special tokens first so っ and ん can inspect the following Romaji char
    resolved: List[Optional[str]] = [None] * len(tokens)
    for idx, tok in enumerate(tokens):
        if tok in ("っ", "ん", "ー"):
            continue
        if tok in MORA_TABLE:
            resolved[idx] = _pick_mora_romaji(tok, style, rng)
        else:
            resolved[idx] = ""

    parts: List[str] = []
    for idx, tok in enumerate(tokens):
        if tok == "っ":
            # Look ahead to next resolved consonant
            nxt = resolved[idx + 1] if idx + 1 < len(tokens) else None
            if nxt and nxt[0] not in _VOWEL_CHARS and nxt[0] != "n":
                parts.append(nxt[0])
            else:
                parts.append(_pick_mora_romaji("っ", style, rng))
        elif tok == "ん":
            nxt = resolved[idx + 1] if idx + 1 < len(tokens) else None
            if idx == len(tokens) - 1:
                # Word-final 'ん': iOS swipe users often stop at single 'n'
                parts.append("n" if rng.random() < cfg.final_single_n_prob else "nn")
            elif nxt and nxt[0] not in _N_BLOCK_NEXT:
                parts.append("n" if rng.random() < cfg.mid_consonant_single_n_prob else "nn")
            else:
                parts.append("nn" if rng.random() < cfg.mid_vowel_y_nn_prob else "n")
        elif tok == "ー":
            prev_str = parts[-1] if parts else ""
            last_vowel = prev_str[-1] if prev_str and prev_str[-1] in _LAST_VOWEL_FOR_CHOONPU else ""
            p = rng.random()
            if cfg.hyphen_key_available:
                if p < 0.65:
                    parts.append("-")
                elif p < 0.88 and last_vowel:
                    parts.append(last_vowel)
                # else omit choonpu (user relies on IME correction)
            else:
                if p < 0.68 and last_vowel:
                    parts.append(last_vowel)
                # else omit
        else:
            parts.append(resolved[idx] or "")

    return "".join(parts)


# Hiragana vocabulary for auxiliary Multi-Task CTC head & 4-gram LM (86 symbols + blank=0)
HIRA_CHARS: Tuple[str, ...] = tuple(chr(c) for c in range(0x3041, 0x3094)) + ("ゔ", "ー")
HIRA_TO_ID: Dict[str, int] = {ch: i + 1 for i, ch in enumerate(HIRA_CHARS)}
ID_TO_HIRA: Dict[int, str] = {i + 1: ch for i, ch in enumerate(HIRA_CHARS)}
HIRA_VOCAB_SIZE = len(HIRA_CHARS) + 1


def encode_hiragana(text: str) -> List[int]:
    hira = katakana_to_hiragana(text)
    return [HIRA_TO_ID[ch] for ch in hira if ch in HIRA_TO_ID]


def decode_hiragana(ids: List[int]) -> str:
    return "".join(ID_TO_HIRA[i] for i in ids if i in ID_TO_HIRA)
