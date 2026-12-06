"""Compact Sumire Language Model (.slm) builder & reader for Sumire Lite.

Bundles TWO lightweight, KKC-decoupled structures into a single ~0.75-1.0 MB binary:
  1. Quantized Hiragana Character 4-gram Backoff LM (uint8 log-probs in [-12.0, 0.0],
     sorted packed uint32 keys -> O(log N) binary search, zero hash collisions, trivial C++20).
  2. Compact Hiragana Reading Mini-Trie (top 100K-150K readings from KKC submodule,
     packed array of (char_id, flags, child_start, child_count) -> ~0.2 MB, O(log deg) step API).

This keeps `kotlin-kana-kanji-converter` 100% unmodified while allowing the entire
encoder + synchronized CTC beam search to run inside C++20 in a single JNI call!
"""

from __future__ import annotations

import argparse
import bisect
import math
import struct
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from sumire_glide.data_prep.romaji_expander import HIRA_TO_ID, ID_TO_HIRA, katakana_to_hiragana

SLM_MAGIC = b"SLM1"
SLM_VERSION = 1

# Symbol IDs in .slm (fit in 7 bits -> 4-gram packs cleanly into uint32!)
# 0 = unused/pad, 1..85 = Hiragana chars (HIRA_TO_ID), 86 = <BOS>, 87 = <EOS>
BOS_ID = 86
EOS_ID = 87
LOGPROB_MIN = -12.0
LOGPROB_MAX = 0.0


def quantize_logprob_u8(lp: float) -> int:
    clamped = max(LOGPROB_MIN, min(LOGPROB_MAX, float(lp)))
    return int(round((clamped - LOGPROB_MIN) / (LOGPROB_MAX - LOGPROB_MIN) * 255.0))


def dequantize_logprob_u8(q: int) -> float:
    return LOGPROB_MIN + (float(q) / 255.0) * (LOGPROB_MAX - LOGPROB_MIN)


def pack_ngram_key(c0: int, c1: int, c2: int, c3: int) -> int:
    """Pack up to 4 symbol IDs (each < 128) into a single uint32."""
    return (c0 & 0x7F) | ((c1 & 0x7F) << 7) | ((c2 & 0x7F) << 14) | ((c3 & 0x7F) << 21)


class CompactReadingTrie:
    """Array-packed Hiragana reading Trie supporting O(log deg) step transitions.

    Each node stores its sorted children slice [child_start, child_start + child_count),
    plus `is_word_end` flag and quantized unigram word bonus.
    """

    def __init__(
        self,
        child_start: np.ndarray,
        child_count: np.ndarray,
        char_id: np.ndarray,
        is_end: np.ndarray,
    ) -> None:
        self.child_start = child_start  # uint32 [num_nodes]
        self.child_count = child_count  # uint8  [num_nodes]
        self.char_id = char_id          # uint8  [num_nodes]
        self.is_end = is_end            # uint8  [num_nodes]

    @classmethod
    def build(cls, readings: Sequence[str]) -> "CompactReadingTrie":
        """Build BFS-packed compact trie from a list of Hiragana strings."""
        # Temporary Python tree: node_id -> {char_id: child_node_id}
        children: List[Dict[int, int]] = [{}]
        ends: List[bool] = [False]

        for word in readings:
            hira = katakana_to_hiragana(word.strip())
            ids = [HIRA_TO_ID[ch] for ch in hira if ch in HIRA_TO_ID]
            if not ids:
                continue
            cur = 0
            for cid in ids:
                nxt = children[cur].get(cid)
                if nxt is None:
                    nxt = len(children)
                    children[cur][cid] = nxt
                    children.append({})
                    ends.append(False)
                cur = nxt
            ends[cur] = True

        # Repack in BFS order so each node's children are contiguous and sorted by char_id
        num_nodes = len(children)
        child_start = np.zeros(num_nodes, dtype=np.uint32)
        child_count = np.zeros(num_nodes, dtype=np.uint8)
        char_id_arr = np.zeros(num_nodes, dtype=np.uint8)
        is_end_arr = np.zeros(num_nodes, dtype=np.uint8)

        bfs_old = [0]
        is_end_arr[0] = 1 if ends[0] else 0
        next_free = 1

        head = 0
        while head < len(bfs_old):
            old_u = bfs_old[head]
            new_u = head
            items = sorted(children[old_u].items(), key=lambda kv: kv[0])
            if items:
                child_start[new_u] = next_free
                child_count[new_u] = len(items)
                for cid, old_v in items:
                    char_id_arr[next_free] = cid
                    is_end_arr[next_free] = 1 if ends[old_v] else 0
                    bfs_old.append(old_v)
                    next_free += 1
            head += 1

        return cls(child_start, child_count, char_id_arr, is_end_arr)

    def step(self, node_id: int, char_id: int) -> int:
        """Advance one Hiragana char_id from node_id. Returns -1 if no transition exists."""
        if node_id < 0:
            return -1
        start = int(self.child_start[node_id])
        cnt = int(self.child_count[node_id])
        if cnt == 0:
            return -1
        # Binary search in contiguous sorted char_id slice
        lo, hi = start, start + cnt - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            val = int(self.char_id[mid])
            if val == char_id:
                return mid
            elif val < char_id:
                lo = mid + 1
            else:
                hi = mid - 1
        return -1

    def step_str(self, node_id: int, text: str) -> int:
        cur = node_id
        for ch in text:
            cid = HIRA_TO_ID.get(ch)
            if cid is None:
                return -1
            cur = self.step(cur, cid)
            if cur < 0:
                return -1
        return cur

    def is_word_end(self, node_id: int) -> bool:
        return node_id >= 0 and bool(self.is_end[node_id])


class SumireKanaLM:
    """Compact Hiragana 4-gram backoff LM + Reading Mini-Trie (.slm)."""

    def __init__(
        self,
        unigram_lp: np.ndarray,
        ngram_keys: np.ndarray,
        ngram_vals_u8: np.ndarray,
        trie: CompactReadingTrie,
    ) -> None:
        self.unigram_lp = unigram_lp          # float32 [88]
        self.ngram_keys = ngram_keys          # uint32 [M] sorted
        self.ngram_vals_u8 = ngram_vals_u8    # uint8  [M]
        self.trie = trie

    def _lookup(self, key: int) -> Optional[float]:
        idx = int(np.searchsorted(self.ngram_keys, key))
        if idx < len(self.ngram_keys) and int(self.ngram_keys[idx]) == key:
            return dequantize_logprob_u8(int(self.ngram_vals_u8[idx]))
        return None

    def score_char(self, history: Sequence[int], next_id: int) -> float:
        """Compute backed-off log P(next_id | history) using 4 -> 3 -> 2 -> 1-gram."""
        h = list(history[-3:])
        # Pad short histories with BOS_ID
        while len(h) < 3:
            h.insert(0, BOS_ID)

        # 4-gram
        lp = self._lookup(pack_ngram_key(h[0], h[1], h[2], next_id))
        if lp is not None:
            return lp
        # 3-gram (backoff penalty -0.35)
        lp = self._lookup(pack_ngram_key(0, h[1], h[2], next_id))
        if lp is not None:
            return lp - 0.35
        # 2-gram (backoff penalty -0.70)
        lp = self._lookup(pack_ngram_key(0, 0, h[2], next_id))
        if lp is not None:
            return lp - 0.70
        # 1-gram fallback
        if 0 <= next_id < len(self.unigram_lp):
            return float(self.unigram_lp[next_id]) - 1.05
        return LOGPROB_MIN

    def score_string(self, hiragana: str) -> float:
        ids = [HIRA_TO_ID[ch] for ch in hiragana if ch in HIRA_TO_ID]
        hist: List[int] = []
        total = 0.0
        for cid in ids:
            total += self.score_char(hist, cid)
            hist.append(cid)
        total += self.score_char(hist, EOS_ID)
        return total

    @classmethod
    def build(
        cls,
        weighted_texts: Iterable[Tuple[str, float]],
        trie_readings: Sequence[str],
        max_ngrams: int = 160000,
        min_count: float = 2.0,
    ) -> "SumireKanaLM":
        """Train a compact pruned 4-gram LM + Reading Mini-Trie."""
        c1: Counter[int] = Counter()
        c2: Counter[Tuple[int, int]] = Counter()
        c3: Counter[Tuple[int, int, int]] = Counter()
        c4: Counter[Tuple[int, int, int, int]] = Counter()

        for text, weight in weighted_texts:
            hira = katakana_to_hiragana(text.strip())
            ids = [HIRA_TO_ID[ch] for ch in hira if ch in HIRA_TO_ID]
            if not ids:
                continue
            seq = [BOS_ID, BOS_ID, BOS_ID] + ids + [EOS_ID]
            for i in range(3, len(seq)):
                w = float(weight)
                c1[seq[i]] += w
                c2[(seq[i - 1], seq[i])] += w
                c3[(seq[i - 2], seq[i - 1], seq[i])] += w
                c4[(seq[i - 3], seq[i - 2], seq[i - 1], seq[i])] += w

        # Unigram log-probs with Laplace smoothing
        total_1 = sum(c1.values()) + 88.0
        unigram_lp = np.full(88, LOGPROB_MIN, dtype=np.float32)
        for sid in range(1, 88):
            unigram_lp[sid] = float(math.log((c1.get(sid, 0.0) + 1.0) / total_1))

        # Denominators for 2/3/4-grams
        ctx2: Counter[int] = Counter()
        for (a, _), v in c2.items():
            ctx2[a] += v
        ctx3: Counter[Tuple[int, int]] = Counter()
        for (a, b, _), v in c3.items():
            ctx3[(a, b)] += v
        ctx4: Counter[Tuple[int, int, int]] = Counter()
        for (a, b, c, _), v in c4.items():
            ctx4[(a, b, c)] += v

        # Score candidate n-grams by frequency * |deviation from lower order| (entropy-like pruning)
        entries: List[Tuple[float, int, int]] = []  # (importance, packed_key, q_logprob)

        for (a, b), cnt in c2.items():
            if cnt < min_count:
                continue
            lp = math.log((cnt + 0.25) / (ctx2[a] + 0.25 * 87.0))
            entries.append((cnt, pack_ngram_key(0, 0, a, b), quantize_logprob_u8(lp)))

        for (a, b, c), cnt in c3.items():
            if cnt < min_count:
                continue
            lp = math.log((cnt + 0.15) / (ctx3[(a, b)] + 0.15 * 87.0))
            entries.append((cnt * 1.1, pack_ngram_key(0, a, b, c), quantize_logprob_u8(lp)))

        for (a, b, c, d), cnt in c4.items():
            if cnt < min_count:
                continue
            lp = math.log((cnt + 0.10) / (ctx4[(a, b, c)] + 0.10 * 87.0))
            entries.append((cnt * 1.2, pack_ngram_key(a, b, c, d), quantize_logprob_u8(lp)))

        # Keep top max_ngrams by importance, then sort by packed uint32 key
        entries.sort(key=lambda x: x[0], reverse=True)
        entries = entries[:max_ngrams]
        entries.sort(key=lambda x: x[1])

        ngram_keys = np.array([e[1] for e in entries], dtype=np.uint32)
        ngram_vals = np.array([e[2] for e in entries], dtype=np.uint8)
        trie = CompactReadingTrie.build(trie_readings)
        return cls(unigram_lp, ngram_keys, ngram_vals, trie)

    def save(self, path: str | Path) -> int:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        n_ngrams = len(self.ngram_keys)
        n_nodes = len(self.trie.child_start)
        with p.open("wb") as f:
            f.write(struct.pack("<4s4I", SLM_MAGIC, SLM_VERSION, len(self.unigram_lp), n_ngrams, n_nodes))
            f.write(self.unigram_lp.astype(np.float32).tobytes())
            f.write(self.ngram_keys.astype(np.uint32).tobytes())
            f.write(self.ngram_vals_u8.astype(np.uint8).tobytes())
            f.write(self.trie.child_start.astype(np.uint32).tobytes())
            f.write(self.trie.child_count.astype(np.uint8).tobytes())
            f.write(self.trie.char_id.astype(np.uint8).tobytes())
            f.write(self.trie.is_end.astype(np.uint8).tobytes())
        return p.stat().st_size

    @classmethod
    def load(cls, path: str | Path) -> "SumireKanaLM":
        p = Path(path)
        with p.open("rb") as f:
            magic, version, n_uni, n_ngrams, n_nodes = struct.unpack("<4s4I", f.read(20))
            if magic != SLM_MAGIC or version != SLM_VERSION:
                raise ValueError(f"Invalid SLM header: {magic!r} v{version}")
            unigram_lp = np.frombuffer(f.read(4 * n_uni), dtype=np.float32).copy()
            ngram_keys = np.frombuffer(f.read(4 * n_ngrams), dtype=np.uint32).copy()
            ngram_vals = np.frombuffer(f.read(n_ngrams), dtype=np.uint8).copy()
            child_start = np.frombuffer(f.read(4 * n_nodes), dtype=np.uint32).copy()
            child_count = np.frombuffer(f.read(n_nodes), dtype=np.uint8).copy()
            char_id = np.frombuffer(f.read(n_nodes), dtype=np.uint8).copy()
            is_end = np.frombuffer(f.read(n_nodes), dtype=np.uint8).copy()
        return cls(unigram_lp, ngram_keys, ngram_vals, CompactReadingTrie(child_start, child_count, char_id, is_end))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build compact Sumire .slm (4-gram Kana LM + Reading Mini-Trie).")
    parser.add_argument("--chunks-tsv", type=Path, required=True)
    parser.add_argument("--sentences-txt", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("artifacts/sumire_kana_v1.slm"))
    parser.add_argument("--max-ngrams", type=int, default=140000)
    parser.add_argument("--max-trie-words", type=int, default=120000)
    args = parser.parse_args()

    weighted_texts: List[Tuple[str, float]] = []
    trie_readings: List[str] = []
    with args.chunks_tsv.open("r", encoding="utf-8") as f:
        header = f.readline()
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 2:
                continue
            yomi, w = parts[0], float(parts[1])
            weighted_texts.append((yomi, max(1.0, w)))
            if len(trie_readings) < args.max_trie_words:
                trie_readings.append(yomi)

    if args.sentences_txt is not None and args.sentences_txt.exists():
        with args.sentences_txt.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    weighted_texts.append((s, 2.0))

    lm = SumireKanaLM.build(weighted_texts, trie_readings, max_ngrams=args.max_ngrams)
    nbytes = lm.save(args.output)
    print(f"Saved {args.output}: {nbytes / 1024:.1f} KB (ngrams={len(lm.ngram_keys)}, trie_nodes={len(lm.trie.child_start)})")


if __name__ == "__main__":
    main()
