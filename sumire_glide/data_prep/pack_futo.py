"""Download, clean, auto-normalize, session-split (80/20), and binary-pack futo-org/swipe.futo.org (MIT).

Verified against actual futo-org/swipe.futo.org JSONL schema:
  {
    "id": ..., "session": "...", "sentence": "...", "word_idx": ..., "word": "computer",
    "distance": 432.85,              # cumulative pixel/path distance (NOT an error < 0.45!)
    "canvas_width": 1080.0, "canvas_height": 2184.0,
    "potentially_invalid_sentence": false,
    "data": [{"t": 1724397816185, "x": 0.135, "y": 0.528}, ...]
  }

Packed binary format (~350-450 MB RAM/mmap):
    coords_f16.npy   : [N_pts, 3] float16 (x, y, dt_ms)
    offsets_i64.npy  : [N_samples + 1] int64
    targets_u8.npy   : [N_chars] uint8 (CHAR_TO_ID 1..27)
    tgt_off_i64.npy  : [N_samples + 1] int64
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from sumire_glide.synth.layout_aug import decode_romaji, encode_romaji

_WORD_RE = re.compile(r"^[a-z]{2,20}$")

# Real Japanese-origin / Romaji-structured words present in Wikipedia / English text
JAPANESE_LOANWORDS = {
    "tokyo", "kyoto", "osaka", "nagoya", "sapporo", "fukuoka", "yokohama", "kobe",
    "nara", "okinawa", "hokkaido", "honshu", "kyushu", "shikoku", "shinjuku", "shibuya",
    "akihabara", "ginza", "sendai", "hiroshima", "nagasaki", "kanazawa", "kamakura",
    "fuji", "nippon", "nihon", "japan", "japanese",
    "anime", "manga", "otaku", "cosplay", "kawaii", "senpai", "sensei", "kohai",
    "sushi", "ramen", "udon", "soba", "tempura", "teriyaki", "wasabi", "matcha",
    "sake", "miso", "tofu", "bento", "gyoza", "yakitori", "tonkatsu", "onigiri",
    "mochi", "dango", "natto", "edamame", "sashimi", "izakaya", "wagyu",
    "samurai", "ninja", "shogun", "daimyo", "ronin", "katana", "geisha", "kabuki",
    "haiku", "origami", "ikebana", "bonsai", "kimono", "yukata", "tatami", "futon",
    "shinto", "torii", "kami", "dojo", "karate", "judo", "kendo", "sumo", "aikido",
    "tsunami", "typhoon", "sakura", "koi", "shiba", "akita", "tanuki", "kitsune",
    "karaoke", "sudoku", "emoji", "kaizen", "kanban", "ikigai", "wabi", "sabi",
    "honda", "toyota", "nissan", "mazda", "subaru", "suzuki", "kawasaki", "yamaha",
    "sony", "nintendo", "sega", "capcom", "konami", "bandai", "namco", "canon",
    "nikon", "seiko", "casio", "toshiba", "hitachi", "fujitsu", "panasonic", "sharp",
    "mitsubishi", "rakuten", "uniqlo", "muji", "asics", "shimano", "makita",
    "pikachu", "mario", "zelda", "pokemon", "godzilla", "ghibli", "miyazaki",
    "kurosawa", "murakami", "yakuza", "mahjong", "pachinko", "shinkansen",
}


def session_is_holdout(session_id: str, holdout_frac: float = 0.20) -> bool:
    """Deterministic hash split by donor session (guarantees zero user leakage)."""
    digest = hashlib.blake2b(session_id.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little") / float(1 << 64)
    return val < holdout_frac


def _extract_canvas_dims(rec: Dict) -> Tuple[Optional[float], Optional[float]]:
    """Detect optional canvas width/height fields in FUTO JSONL records."""
    w = rec.get("canvas_width") or rec.get("canvasWidth") or rec.get("width")
    h = rec.get("canvas_height") or rec.get("canvasHeight") or rec.get("height")
    if (w is None or h is None) and isinstance(rec.get("canvas"), dict):
        w = w or rec["canvas"].get("width") or rec["canvas"].get("w")
        h = h or rec["canvas"].get("height") or rec["canvas"].get("h")
    try:
        wf = float(w) if w is not None else None
        hf = float(h) if h is not None else None
        if wf and hf and wf > 2.0 and hf > 2.0:
            return wf, hf
    except (TypeError, ValueError):
        pass
    return None, None


def parse_futo_record(
    rec: Dict,
    min_points: int = 4,
    max_points: int = 400,
    min_duration_ms: float = 30.0,
    max_duration_ms: float = 5000.0,
    min_norm_path_len: float = 0.03,
    reject_counts: Optional[Counter] = None,
) -> Optional[Tuple[str, np.ndarray, str]]:
    """Validate and convert one FUTO JSONL record into (session, [T, 3] float16, clean_word)."""
    def rej(reason: str) -> None:
        if reject_counts is not None:
            reject_counts[reason] += 1

    if rec.get("potentially_invalid_sentence") is True:
        rej("invalid_sentence")
        return None

    raw_word = str(rec.get("word", "")).strip().lower()
    clean_word = raw_word.strip(".,!?;:\"'()[]{}")
    if not _WORD_RE.match(clean_word):
        rej("word_regex")
        return None

    # Filter out non-QWERTY layouts if layout metadata is explicitly present
    layout_name = rec.get("layout")
    if isinstance(layout_name, str) and layout_name.lower() not in ("", "qwerty", "en", "en_us", "english"):
        if "qwerty" not in layout_name.lower():
            rej("non_qwerty_layout")
            return None

    pts = rec.get("data") or rec.get("points") or rec.get("trace")
    if not isinstance(pts, list) or not (min_points <= len(pts) <= max_points):
        rej("point_count")
        return None

    canvas_w, canvas_h = _extract_canvas_dims(rec)

    n = len(pts)
    raw_xs = np.empty(n, dtype=np.float32)
    raw_ys = np.empty(n, dtype=np.float32)
    raw_ts = np.empty(n, dtype=np.float64)

    for i, p in enumerate(pts):
        try:
            if isinstance(p, dict):
                x = float(p["x"])
                y = float(p["y"])
                t = float(p["t"])
            elif isinstance(p, (list, tuple)) and len(p) >= 3:
                x, y, t = float(p[0]), float(p[1]), float(p[2])
            else:
                rej("point_format")
                return None
        except (KeyError, TypeError, ValueError, IndexError):
            rej("point_parse")
            return None
        raw_xs[i] = x
        raw_ys[i] = y
        raw_ts[i] = t

    # Normalize pixel coordinates ONLY if raw coordinates exceed normalized [0, 1] scale
    max_xy = float(max(np.max(np.abs(raw_xs)), np.max(np.abs(raw_ys))))
    if max_xy > 2.0:
        if canvas_w is not None and canvas_h is not None:
            raw_xs = raw_xs / canvas_w
            raw_ys = raw_ys / canvas_h
        else:
            rej("unnormalized_xy")
            return None

    if not (np.all((raw_xs >= -0.5) & (raw_xs <= 1.5)) and np.all((raw_ys >= -0.5) & (raw_ys <= 1.5))):
        rej("xy_out_of_bounds")
        return None

    # Drop accidental zero-movement taps using actual normalized path length
    dx = np.diff(raw_xs)
    dy = np.diff(raw_ys)
    norm_path_len = float(np.sqrt(dx * dx + dy * dy).sum())
    if norm_path_len < min_norm_path_len:
        rej("too_short_path")
        return None

    # Handle timestamps whether in milliseconds (typical epoch ms) or seconds
    total_raw = float(raw_ts[-1] - raw_ts[0])
    if 0.030 <= total_raw <= 5.0:
        raw_ts = raw_ts * 1000.0
    total_ms = float(raw_ts[-1] - raw_ts[0])
    if not (min_duration_ms <= total_ms <= max_duration_ms):
        rej("duration")
        return None

    dts = np.zeros(n, dtype=np.float32)
    dts[1:] = np.clip(np.diff(raw_ts), 0.0, 500.0).astype(np.float32)

    arr = np.empty((n, 3), dtype=np.float32)
    arr[:, 0] = raw_xs
    arr[:, 1] = raw_ys
    arr[:, 2] = dts

    session = str(rec.get("session") or rec.get("user") or "unknown")
    return session, arr.astype(np.float16), clean_word


class PackedSwipeWriter:
    """Accumulates variable-length swipes and writes flat mmap-friendly numpy arrays."""

    def __init__(self) -> None:
        self.coords_chunks: List[np.ndarray] = []
        self.offsets: List[int] = [0]
        self.targets: List[int] = []
        self.tgt_offsets: List[int] = [0]
        self.n_pts: int = 0

    def add(self, coords_f16: np.ndarray, word: str) -> None:
        ids = encode_romaji(word)
        if not ids:
            return
        self.coords_chunks.append(coords_f16)
        self.n_pts += len(coords_f16)
        self.offsets.append(self.n_pts)
        self.targets.extend(ids)
        self.tgt_offsets.append(len(self.targets))

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def save(self, out_dir: Path) -> Dict[str, object]:
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.coords_chunks:
            coords = np.concatenate(self.coords_chunks, axis=0)
            x_min, x_max = float(coords[:, 0].min()), float(coords[:, 0].max())
            y_min, y_max = float(coords[:, 1].min()), float(coords[:, 1].max())
        else:
            coords = np.zeros((0, 3), dtype=np.float16)
            x_min = x_max = y_min = y_max = 0.0
        offsets = np.array(self.offsets, dtype=np.int64)
        targets = np.array(self.targets, dtype=np.uint8)
        tgt_offsets = np.array(self.tgt_offsets, dtype=np.int64)

        np.save(out_dir / "coords_f16.npy", coords)
        np.save(out_dir / "offsets_i64.npy", offsets)
        np.save(out_dir / "targets_u8.npy", targets)
        np.save(out_dir / "tgt_off_i64.npy", tgt_offsets)
        return {
            "num_samples": len(self),
            "num_points": int(len(coords)),
            "bytes": int(coords.nbytes + offsets.nbytes + targets.nbytes + tgt_offsets.nbytes),
            "x_range": [round(x_min, 3), round(x_max, 3)],
            "y_range": [round(y_min, 3), round(y_max, 3)],
        }


class PackedSwipeDataset:
    """Zero-copy mmap reader for packed swipe trajectories."""

    def __init__(self, pack_dir: str | Path, in_memory: bool = True) -> None:
        p = Path(pack_dir)
        mmap_mode = None if in_memory else "r"
        self.coords = np.load(p / "coords_f16.npy", mmap_mode=mmap_mode)
        self.offsets = np.load(p / "offsets_i64.npy", mmap_mode=mmap_mode)
        self.targets = np.load(p / "targets_u8.npy", mmap_mode=mmap_mode)
        self.tgt_offsets = np.load(p / "tgt_off_i64.npy", mmap_mode=mmap_mode)

    def __len__(self) -> int:
        return int(len(self.offsets) - 1)

    def get(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        s0, s1 = int(self.offsets[idx]), int(self.offsets[idx + 1])
        c = self.coords[s0:s1].astype(np.float32)
        t0, t1 = int(self.tgt_offsets[idx]), int(self.tgt_offsets[idx + 1])
        tgt = self.targets[t0:t1].astype(np.int64)
        return c[:, :2], c[:, 2], tgt

    def get_word(self, idx: int) -> str:
        t0, t1 = int(self.tgt_offsets[idx]), int(self.tgt_offsets[idx + 1])
        return decode_romaji(self.targets[t0:t1].tolist())


def _iter_jsonl_lines(path: Path) -> Iterable[str]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
            yield from f
    else:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            yield from f


def pack_jsonl_files(
    jsonl_paths: Sequence[Path],
    output_root: Path,
    holdout_frac: float = 0.20,
    max_records: Optional[int] = None,
) -> Dict[str, Dict[str, object]]:
    """Pack one or more FUTO JSONL files into disjoint train80, holdout20, and ja_loanwords packs."""
    train_writer = PackedSwipeWriter()
    holdout_writer = PackedSwipeWriter()
    loanword_writer = PackedSwipeWriter()
    rejects: Counter = Counter()

    seen_raw = 0
    kept = 0
    for path in jsonl_paths:
        print(f"Reading {path} ...", flush=True)
        for line in _iter_jsonl_lines(path):
            if max_records is not None and kept >= max_records:
                break
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                rejects["json_error"] += 1
                continue
            seen_raw += 1
            if seen_raw == 1:
                sample_pts = (rec.get("data") or [])[:2]
                print(
                    f"Sample record: word={rec.get('word')!r} distance={rec.get('distance')} "
                    f"canvas=({rec.get('canvas_width')},{rec.get('canvas_height')}) "
                    f"pts[:2]={sample_pts}",
                    flush=True,
                )
            parsed = parse_futo_record(rec, reject_counts=rejects)
            if parsed is None:
                continue
            session, coords_f16, word = parsed
            kept += 1
            if kept % 200000 == 0:
                print(f"  ... kept {kept:,} / seen {seen_raw:,}", flush=True)
            if session_is_holdout(session, holdout_frac=holdout_frac):
                holdout_writer.add(coords_f16, word)
                if word in JAPANESE_LOANWORDS:
                    loanword_writer.add(coords_f16, word)
            else:
                train_writer.add(coords_f16, word)
        if max_records is not None and kept >= max_records:
            break

    print(f"Processed {seen_raw:,} raw records -> kept {kept:,} clean QWERTY swipes.", flush=True)
    if rejects:
        print(f"Rejection breakdown: {dict(rejects)}", flush=True)
    if kept == 0:
        raise RuntimeError(f"Zero records kept from {jsonl_paths}! Rejections={dict(rejects)}")

    stats = {
        "train80": train_writer.save(output_root / "futo_train80"),
        "holdout20": holdout_writer.save(output_root / "futo_holdout20"),
        "holdout_ja_loanwords": loanword_writer.save(output_root / "futo_holdout_ja_loanwords"),
    }
    return stats


def download_futo_from_hf(cache_dir: Path, include_extra_runs: bool = False) -> List[Path]:
    """Download futo-org/swipe.futo.org (MIT) JSONL files via huggingface_hub."""
    from huggingface_hub import hf_hub_download, list_repo_files

    repo_id = "futo-org/swipe.futo.org"
    all_files = list_repo_files(repo_id=repo_id, repo_type="dataset")
    jsonl_files = [f for f in all_files if f.endswith(".jsonl") or f.endswith(".jsonl.gz")]
    if not include_extra_runs:
        primary = [f for f in jsonl_files if any(k in f.lower() for k in ("train", "dev", "test"))]
        if primary:
            jsonl_files = primary

    print(f"Downloading {len(jsonl_files)} files from {repo_id}: {jsonl_files}", flush=True)
    local_paths: List[Path] = []
    cache_dir.mkdir(parents=True, exist_ok=True)
    for rel in jsonl_files:
        p = hf_hub_download(
            repo_id=repo_id,
            filename=rel,
            repo_type="dataset",
            local_dir=str(cache_dir),
        )
        local_paths.append(Path(p))
    return local_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack futo-org/swipe.futo.org (MIT) into mmap binaries.")
    parser.add_argument("--input-dir", type=Path, default=None, help="Directory with local .jsonl/.jsonl.gz files")
    parser.add_argument("--download-hf", action="store_true", help="Download from Hugging Face Hub")
    parser.add_argument("--include-extra-runs", action="store_true", help="Also include swipe2..swipe5 files")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/futo"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/packed"))
    parser.add_argument("--holdout-frac", type=float, default=0.20)
    parser.add_argument("--max-records", type=int, default=None)
    args = parser.parse_args()

    if args.download_hf:
        paths = download_futo_from_hf(args.cache_dir, include_extra_runs=args.include_extra_runs)
    elif args.input_dir is not None:
        paths = sorted(list(args.input_dir.rglob("*.jsonl")) + list(args.input_dir.rglob("*.jsonl.gz")))
    else:
        raise SystemExit("Specify either --download-hf or --input-dir")

    stats = pack_jsonl_files(
        paths,
        output_root=args.output_dir,
        holdout_frac=args.holdout_frac,
        max_records=args.max_records,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
