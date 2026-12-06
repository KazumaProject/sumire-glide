"""Read-only vocabulary & Japanese bunsetsu chunk extractor.

Strictly READ-ONLY against `third_party/kotlin-kana-kanji-converter`!
Extracts:
  1. Japanese readings + cost-derived weights from KKC submodule assets:
     - src/main/classification/distribution-candidates.tsv.gz
     - src/main/bin/{names.txt, only_neologd.txt.zip, only_wiki.txt.zip,
                     place.txt.zip, wiki_neologd_common.txt.zip, kotowaza.tsv}
     - src/main/resources/atok-unigram-dictionary.txt
     - optional upstream Mozc core dictionary00..09.txt (BSD-3-Clause) if provided
  2. Optional Japanese text corpora (Wikipedia JA / Tatoeba / Aozora) chunked via SudachiPy
     into realistic 1-swipe units (single morphemes + bunsetsu chunks like 'きょうは',
     'たべたい', 'てんきですね') + continuous Hiragana text stream for 4-gram LM training.
  3. English mixed-input vocabulary from KKC's `english-ime/data/catalog/words/*.tsv`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from sumire_glide.data_prep.romaji_expander import (
    expand_hiragana_to_romaji,
    is_valid_hiragana_reading,
    katakana_to_hiragana,
)

_EN_WORD_RE = re.compile(r"^[a-z]{2,18}$")

# High-frequency core Japanese particles, auxiliaries, pronouns, and everyday bunsetsu
# Ensures strong baseline coverage even before adding external Wikipedia/Tatoeba corpora.
CORE_EVERYDAY_CHUNKS: List[Tuple[str, float]] = [
    ("は", 5000), ("が", 5000), ("を", 5000), ("に", 5000), ("で", 5000),
    ("と", 5000), ("の", 5000), ("も", 4500), ("へ", 2500), ("から", 4000),
    ("まで", 3500), ("より", 2500), ("ので", 3500), ("のに", 2500), ("けど", 3500),
    ("けれど", 2000), ("です", 5000), ("ます", 5000), ("でした", 4000), ("ました", 4500),
    ("ません", 4000), ("ない", 4500), ("なかった", 3500), ("ですね", 4000), ("ですよ", 3500),
    ("ますね", 3000), ("ますか", 3500), ("ですか", 4000), ("これ", 4000), ("それ", 4000),
    ("あれ", 3000), ("どれ", 2500), ("ここ", 3500), ("そこ", 3500), ("どこ", 3500),
    ("いつ", 3500), ("なに", 4000), ("なんで", 3000), ("どうして", 3000), ("どう", 3500),
    ("きょう", 4500), ("きょうは", 4000), ("あした", 4500), ("きのう", 3500), ("いま", 4500),
    ("にほん", 4000), ("にほんご", 3500), ("とうきょう", 4000), ("おおさか", 3000),
    ("ありがとう", 4500), ("ありがとうございます", 4000), ("よろしく", 4500),
    ("おねがいします", 4000), ("すみません", 4000), ("ごめんなさい", 3500),
    ("おはよう", 4000), ("こんにちは", 4000), ("こんばんは", 3500), ("おつかれさま", 3500),
    ("だいじょうぶ", 4000), ("わかりました", 4000), ("おもしろい", 3500), ("たのしい", 3500),
    ("うれしい", 3500), ("おいしい", 3500), ("たべる", 3500), ("たべたい", 3500),
    ("たべました", 3000), ("いく", 4000), ("いきます", 3500), ("いってきます", 3000),
    ("くる", 3500), ("きます", 3000), ("みる", 4000), ("みます", 3500), ("する", 4500),
    ("します", 4500), ("しました", 4000), ("できる", 4000), ("できます", 3500),
    ("てんき", 3500), ("でんき", 3000), ("かんじ", 3500), ("きって", 3000), ("きて", 3500),
    ("まって", 4000), ("まて", 2500), ("やっぱり", 4000), ("やはり", 3000), ("もっと", 4000),
    ("ちょっと", 4500), ("ずっと", 4000), ("きっと", 3500), ("ぜったい", 3500),
    ("ほんとう", 4000), ("ほんと", 4000), ("かんたん", 3500), ("ぜんぜん", 3500),
    ("らーめん", 3000), ("こーひー", 3000), ("すまほ", 3500), ("ぱそこん", 3000),
    ("しゃしん", 3500), ("しごと", 4000), ("じかん", 4000), ("ちがう", 3500),
    ("つぎ", 3500), ("つかう", 3500), ("ふつう", 3500), ("べんり", 3500),
    ("こう", 3000), ("きゅう", 3000), ("こい", 3000), ("かい", 3000), ("きょ", 2000),
]


def _cost_to_weight(cost: int) -> float:
    """Convert Mozc-style integer word cost (lower = more frequent) into positive sampling weight."""
    c = max(0, min(15000, int(cost)))
    # Typical common Mozc words: cost 2500-6500; rare proper nouns: 8000-11000
    return float(math.exp(-(c - 4000.0) / 1400.0))


def _iter_tsv_lines_from_path(path: Path) -> Iterable[str]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
            yield from f
    elif path.suffix == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            for name in zf.namelist():
                if name.endswith("/"):
                    continue
                with zf.open(name, "r") as raw:
                    for b in raw:
                        yield b.decode("utf-8", errors="ignore")
    else:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            yield from f


def extract_kkc_readings(
    kkc_dir: Path,
    extra_mozc_dir: Optional[Path] = None,
    max_entries_per_file: Optional[int] = None,
) -> Dict[str, Tuple[float, str]]:
    """Read-only extraction of {hiragana_reading: (best_weight, example_surface)} from KKC submodule."""
    readings: Dict[str, Tuple[float, str]] = {}

    def record(yomi_raw: str, cost: int, surface: str, boost: float = 1.0) -> None:
        hira = katakana_to_hiragana(yomi_raw.strip())
        if not (1 <= len(hira) <= 12) or not is_valid_hiragana_reading(hira):
            return
        w = _cost_to_weight(cost) * boost
        prev = readings.get(hira)
        if prev is None or w > prev[0]:
            readings[hira] = (w, surface.strip() or hira)

    # 1. KKC 5-column Mozc-format dictionaries in src/main/bin & resources
    five_col_files = [
        (kkc_dir / "src/main/resources/atok-unigram-dictionary.txt", 3.0),
        (kkc_dir / "src/main/bin/wiki_neologd_common.txt.zip", 1.5),
        (kkc_dir / "src/main/bin/only_wiki.txt.zip", 0.8),
        (kkc_dir / "src/main/bin/only_neologd.txt.zip", 0.8),
        (kkc_dir / "src/main/bin/names.txt", 0.6),
        (kkc_dir / "src/main/bin/place.txt.zip", 0.6),
    ]
    if extra_mozc_dir is not None and extra_mozc_dir.exists():
        for p in sorted(extra_mozc_dir.glob("dictionary*.txt")):
            five_col_files.insert(0, (p, 4.0))

    for fpath, boost in five_col_files:
        if not fpath.exists():
            continue
        count = 0
        for line in _iter_tsv_lines_from_path(fpath):
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 5:
                continue
            try:
                cost = int(parts[3])
            except ValueError:
                continue
            record(parts[0], cost, parts[4], boost=boost)
            count += 1
            if max_entries_per_file is not None and count >= max_entries_per_file:
                break

    # 2. KKC 6-column classified distribution candidates: category\tyomi\tlid\trid\tcost\tsurface
    dist_path = kkc_dir / "src/main/classification/distribution-candidates.tsv.gz"
    if dist_path.exists():
        count = 0
        for line in _iter_tsv_lines_from_path(dist_path):
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 6:
                continue
            try:
                cost = int(parts[4])
            except ValueError:
                continue
            record(parts[1], cost, parts[5], boost=1.2)
            count += 1
            if max_entries_per_file is not None and count >= max_entries_per_file:
                break

    # 3. Ensure core everyday Japanese chunks/particles are strongly represented
    for yomi, freq in CORE_EVERYDAY_CHUNKS:
        w = float(freq) ** 0.65
        prev = readings.get(yomi)
        if prev is None or w > prev[0]:
            readings[yomi] = (w, yomi)

    return readings


def extract_kkc_english_words(kkc_dir: Path, max_words: int = 25000) -> List[Tuple[str, float]]:
    """Read-only extraction of lowercase English vocabulary from KKC english-ime catalog."""
    words_dir = kkc_dir / "english-ime/data/catalog/words"
    counts: Counter[str] = Counter()
    if words_dir.exists():
        for tsv in sorted(words_dir.glob("*.tsv")):
            with tsv.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if not line or line.startswith("#"):
                        continue
                    word = line.split("\t", 1)[0].strip().lower()
                    if _EN_WORD_RE.match(word):
                        counts[word] += 1
    # Also include reading-supplement.tsv
    supp = kkc_dir / "src/main/english/reading-supplement.tsv"
    if supp.exists():
        with supp.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line or line.startswith("#"):
                    continue
                parts = line.rstrip("\r\n").split("\t")
                for col in parts[:2]:
                    w = col.strip().lower()
                    if _EN_WORD_RE.match(w):
                        counts[w] += 2

    ranked = [(w, float(c)) for w, c in counts.most_common(max_words)]
    return ranked


def extract_bunsetsu_from_text_sudachi(
    text_lines: Iterable[str],
    max_lines: Optional[int] = None,
) -> Tuple[Counter[str], List[str]]:
    """Use SudachiPy (Apache 2.0) to extract Japanese single morphemes + bunsetsu chunks
    and full Hiragana sentences (for 4-gram LM training).
    """
    from sudachipy import dictionary, tokenizer

    tok = dictionary.Dictionary().create()
    mode = tokenizer.Tokenizer.SplitMode.C

    chunk_counts: Counter[str] = Counter()
    hira_sentences: List[str] = []

    attached_pos = {"助詞", "助動詞"}
    content_pos = {"名詞", "動詞", "形容詞", "副詞", "代名詞", "感動詞", "接続詞"}

    for line_idx, line in enumerate(text_lines):
        if max_lines is not None and line_idx >= max_lines:
            break
        line = line.strip()
        if not line:
            continue

        morphemes = tok.tokenize(line, mode)
        sent_hira: List[str] = []
        buf_yomi: List[str] = []
        buf_is_content = False

        def flush_buf() -> None:
            nonlocal buf_yomi, buf_is_content
            if buf_yomi:
                joined = "".join(buf_yomi)
                if 1 <= len(joined) <= 10 and is_valid_hiragana_reading(joined):
                    chunk_counts[joined] += 1
            buf_yomi = []
            buf_is_content = False

        for m in morphemes:
            pos0 = m.part_of_speech()[0]
            yomi = katakana_to_hiragana(m.reading_form())
            if not is_valid_hiragana_reading(yomi):
                flush_buf()
                continue
            sent_hira.append(yomi)

            # Single morpheme
            if 1 <= len(yomi) <= 10:
                chunk_counts[yomi] += 1

            # Bunsetsu accumulator: content word + trailing particles/auxiliaries
            if pos0 in attached_pos and buf_is_content and len("".join(buf_yomi)) + len(yomi) <= 10:
                buf_yomi.append(yomi)
            else:
                flush_buf()
                if pos0 in content_pos:
                    buf_yomi = [yomi]
                    buf_is_content = True

        flush_buf()
        if sent_hira:
            hira_sentences.append("".join(sent_hira))
        if (line_idx + 1) % 10000 == 0:
            print(f"  SudachiPy processed {line_idx + 1:,} sentences...", flush=True)

    return chunk_counts, hira_sentences


def save_chunks_tsv(
    out_path: Path,
    readings: Dict[str, Tuple[float, str]],
    corpus_chunks: Optional[Counter[str]] = None,
    alpha: float = 0.65,
    max_rows: int = 250000,
) -> int:
    """Merge KKC dictionary readings + corpus bunsetsu chunks and save smoothed TSV."""
    merged: Dict[str, Tuple[float, str, str]] = {}
    for yomi, (w, surf) in readings.items():
        merged[yomi] = (w, surf, "kkc_dict")

    if corpus_chunks:
        for yomi, freq in corpus_chunks.items():
            w = float(freq) ** alpha * 2.0
            if yomi in merged:
                merged[yomi] = (merged[yomi][0] + w, merged[yomi][1], "both")
            else:
                merged[yomi] = (w, yomi, "corpus_bunsetsu")

    # Filter to practical QWERTY Romaji swipe length (2..18 ASCII chars)
    rows: List[Tuple[str, float, str, str]] = []
    for yomi, (w, surf, src) in merged.items():
        rom = expand_hiragana_to_romaji(yomi)
        if 2 <= len(rom) <= 18:
            rows.append((yomi, w, src, surf))

    rows.sort(key=lambda x: x[1], reverse=True)
    rows = rows[:max_rows]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write("hiragana\tweight\tsource\tsurface\n")
        for yomi, w, src, surf in rows:
            f.write(f"{yomi}\t{w:.6f}\t{src}\t{surf}\n")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Japanese readings/chunks from KKC submodule & corpora.")
    parser.add_argument(
        "--kkc-dir",
        type=Path,
        default=Path("third_party/kotlin-kana-kanji-converter"),
    )
    parser.add_argument("--extra-mozc-dir", type=Path, default=None)
    parser.add_argument("--corpus-txt", type=Path, default=None, help="Optional raw Japanese text file")
    parser.add_argument("--max-corpus-lines", type=int, default=200000)
    parser.add_argument("--output-dir", type=Path, default=Path("data/ja"))
    parser.add_argument("--max-rows", type=int, default=250000)
    args = parser.parse_args()

    readings = extract_kkc_readings(args.kkc_dir, extra_mozc_dir=args.extra_mozc_dir)
    corpus_chunks: Optional[Counter[str]] = None
    hira_sentences: List[str] = []

    if args.corpus_txt is not None and args.corpus_txt.exists():
        with args.corpus_txt.open("r", encoding="utf-8", errors="ignore") as f:
            corpus_chunks, hira_sentences = extract_bunsetsu_from_text_sudachi(
                f, max_lines=args.max_corpus_lines
            )
        lm_corpus_path = args.output_dir / "hiragana_sentences.txt"
        lm_corpus_path.parent.mkdir(parents=True, exist_ok=True)
        with lm_corpus_path.open("w", encoding="utf-8") as f:
            for s in hira_sentences:
                f.write(s + "\n")

    n_ja = save_chunks_tsv(
        args.output_dir / "ja_chunks.tsv",
        readings=readings,
        corpus_chunks=corpus_chunks,
        max_rows=args.max_rows,
    )

    en_words = extract_kkc_english_words(args.kkc_dir)
    en_path = args.output_dir / "en_words.tsv"
    en_path.parent.mkdir(parents=True, exist_ok=True)
    with en_path.open("w", encoding="utf-8") as f:
        f.write("word\tweight\n")
        for w, c in en_words:
            f.write(f"{w}\t{c:.2f}\n")

    print(json.dumps({
        "kkc_unique_readings": len(readings),
        "ja_chunks_saved": n_ja,
        "en_words_saved": len(en_words),
        "hira_sentences": len(hira_sentences),
    }, indent=2))


if __name__ == "__main__":
    main()
