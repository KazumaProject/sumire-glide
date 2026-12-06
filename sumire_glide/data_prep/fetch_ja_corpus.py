"""Stream open-licensed Japanese Wikipedia sentences (CC BY-SA) for bunsetsu & 4-gram LM.

Uses Hugging Face `datasets` streaming mode so Colab doesn't need to download a full multi-GB
Wikipedia dump just to extract 80K-150K clean Japanese sentences!
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

_SENT_SPLIT_RE = re.compile(r"[。！？\n]+")
_HAS_JA_RE = re.compile(r"[\u3041-\u3096\u30A1-\u30F6\u4E00-\u9FFF]")


def fetch_wikipedia_ja_sentences(output_txt: Path, max_sentences: int = 100000) -> int:
    from datasets import load_dataset

    output_txt.parent.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("wikimedia/wikipedia", "20231101.ja", split="train", streaming=True)

    written = 0
    with output_txt.open("w", encoding="utf-8") as f:
        for row in ds:
            text = str(row.get("text", ""))
            for seg in _SENT_SPLIT_RE.split(text):
                s = seg.strip()
                if 6 <= len(s) <= 80 and _HAS_JA_RE.search(s):
                    f.write(s + "\n")
                    written += 1
                    if written >= max_sentences:
                        return written
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream Japanese Wikipedia sentences for bunsetsu extraction.")
    parser.add_argument("--output", type=Path, default=Path("data/raw/wiki_ja_sentences.txt"))
    parser.add_argument("--max-sentences", type=int, default=80000)
    args = parser.parse_args()

    n = fetch_wikipedia_ja_sentences(args.output, max_sentences=args.max_sentences)
    print(f"Saved {n:,} Japanese sentences to {args.output}")


if __name__ == "__main__":
    main()
