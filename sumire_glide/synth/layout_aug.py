"""QWERTY layout geometry, 2D-DCT spectral basis, and geometric co-augmentation.

Follows the layout-agnostic paradigm (FUTO Swipe, arXiv:2606.25247):
- All coordinates live in a normalized [0, 1]^2 bounding box covering the letter grid.
- Co-augmentation applies identical geometric transforms (flips, rotations, scale, shear,
  translation, and optional time-reversal) to BOTH the trajectory AND the key centers,
  preventing the encoder from memorizing English spelling priors when trained on
  futo-org/swipe.futo.org.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Vocabulary for Romaji CTC encoder:
# index 0 = CTC blank
# indices 1..26 = 'a'..'z'
# index 27 = '-' (choonpu / hyphen key when present on layout)
BLANK_ID = 0
CHAR_VOCAB: Tuple[str, ...] = tuple(chr(ord("a") + i) for i in range(26)) + ("-",)
CHAR_TO_ID: Dict[str, int] = {ch: i + 1 for i, ch in enumerate(CHAR_VOCAB)}
ID_TO_CHAR: Dict[int, str] = {i + 1: ch for i, ch in enumerate(CHAR_VOCAB)}
VOCAB_SIZE = len(CHAR_VOCAB) + 1  # 28 (blank + 26 letters + '-')

# Default normalized QWERTY key centers in [0, 1]^2 matching FUTO / standard Android QWERTY.
# Row 0 (y=1/6): q w e r t y u i o p  (10 keys, x = (i + 0.5) / 10)
# Row 1 (y=3/6):  a s d f g h j k l   (9 keys, staggered +0.5 key width, plus optional '-')
# Row 2 (y=5/6):   z x c v b n m      (7 keys, staggered +1.5 key width)
_ROW0 = "qwertyuiop"
_ROW1 = "asdfghjkl"
_ROW2 = "zxcvbnm"


def make_default_qwerty_layout(include_hyphen: bool = True) -> Dict[str, Tuple[float, float]]:
    """Create standard normalized [0, 1]^2 QWERTY key centers."""
    layout: Dict[str, Tuple[float, float]] = {}
    for i, ch in enumerate(_ROW0):
        layout[ch] = ((i + 0.5) / 10.0, 1.0 / 6.0)
    for i, ch in enumerate(_ROW1):
        layout[ch] = ((i + 1.0) / 10.0, 3.0 / 6.0)
    for i, ch in enumerate(_ROW2):
        layout[ch] = ((i + 2.0) / 10.0, 5.0 / 6.0)
    if include_hyphen:
        # Optional hyphen/choonpu key positioned at right edge of row 1/2 (Sumire Japanese QWERTY)
        layout["-"] = (0.95, 5.0 / 6.0)
    return layout


DEFAULT_QWERTY_LAYOUT: Dict[str, Tuple[float, float]] = make_default_qwerty_layout(True)


def layout_dict_to_array(
    layout: Dict[str, Tuple[float, float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert layout dict to (key_coords [27, 2], key_mask [27]) aligned with CHAR_VOCAB."""
    coords = np.zeros((len(CHAR_VOCAB), 2), dtype=np.float32)
    mask = np.zeros((len(CHAR_VOCAB),), dtype=np.bool_)
    for idx, ch in enumerate(CHAR_VOCAB):
        if ch in layout:
            coords[idx, 0] = float(layout[ch][0])
            coords[idx, 1] = float(layout[ch][1])
            mask[idx] = True
    return coords, mask


def compute_dct_basis(
    key_coords: np.ndarray,
    nx: int = 8,
    ny: int = 6,
) -> np.ndarray:
    """Compute separable 2D-DCT-II spatial basis for normalized key centers.

    Args:
        key_coords: [..., V, 2] float array of (x, y) coordinates (typically in [0, 1]).
        nx: Number of horizontal cosine frequencies (0 .. nx-1).
        ny: Number of vertical cosine frequencies (0 .. ny-1).

    Returns:
        basis: [..., V, nx * ny] float32 array where basis[..., v, u*ny + w]
               = cos(pi * u * x_v) * cos(pi * w * y_v) (scaled by orthonormal DCT factors).
    """
    x = np.clip(key_coords[..., 0:1], -0.25, 1.25).astype(np.float32)
    y = np.clip(key_coords[..., 1:2], -0.25, 1.25).astype(np.float32)

    u = np.arange(nx, dtype=np.float32)
    v = np.arange(ny, dtype=np.float32)

    cx = np.cos(math.pi * x * u)  # [..., V, nx]
    cy = np.cos(math.pi * y * v)  # [..., V, ny]

    # Orthonormal scaling so each frequency mode has comparable variance
    sx = np.sqrt(2.0) * np.ones(nx, dtype=np.float32)
    sx[0] = 1.0
    sy = np.sqrt(2.0) * np.ones(ny, dtype=np.float32)
    sy[0] = 1.0
    cx = cx * sx
    cy = cy * sy

    # Outer product per key: [..., V, nx, ny] -> [..., V, nx * ny]
    basis = cx[..., :, None] * cy[..., None, :]
    return basis.reshape(*key_coords.shape[:-1], nx * ny).astype(np.float32)


@dataclass
class CoAugConfig:
    """Geometric co-augmentation parameters applied jointly to trajectory & layout."""

    hflip_prob: float = 0.5
    vflip_prob: float = 0.25
    time_reverse_prob: float = 0.5
    scale_x_range: Tuple[float, float] = (0.80, 1.20)
    scale_y_range: Tuple[float, float] = (0.75, 1.25)
    max_rot_deg: float = 12.0
    max_shear: float = 0.10
    max_translate: float = 0.08
    row_stagger_jitter: float = 0.02


def apply_co_augmentation(
    points_xy: np.ndarray,
    dt_ms: np.ndarray,
    target_ids: np.ndarray,
    key_coords: np.ndarray,
    key_mask: np.ndarray,
    rng: np.random.Generator,
    cfg: Optional[CoAugConfig] = None,
    allow_time_reverse: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply identical geometric transforms to trajectory (x, y) and layout key_coords.

    This is the core mechanism that makes English futo-org/swipe.futo.org data teach
    pure language-agnostic motor physics instead of English spelling priors.
    """
    cfg = cfg or CoAugConfig()
    pts = points_xy.astype(np.float32).copy()
    dt = dt_ms.astype(np.float32).copy()
    tgt = target_ids.astype(np.int64).copy()
    keys = key_coords.astype(np.float32).copy()
    mask = key_mask.copy()

    # Center around (0.5, 0.5)
    pts -= 0.5
    keys -= 0.5

    # 1. Random flips (destroys fixed QWERTY English patterns!)
    if rng.random() < cfg.hflip_prob:
        pts[:, 0] = -pts[:, 0]
        keys[:, 0] = -keys[:, 0]
    if rng.random() < cfg.vflip_prob:
        pts[:, 1] = -pts[:, 1]
        keys[:, 1] = -keys[:, 1]

    # 2. Random scale + shear + rotation (affine matrix around center)
    sx = rng.uniform(*cfg.scale_x_range)
    sy = rng.uniform(*cfg.scale_y_range)
    shx = rng.uniform(-cfg.max_shear, cfg.max_shear)
    shy = rng.uniform(-cfg.max_shear, cfg.max_shear)
    theta = math.radians(rng.uniform(-cfg.max_rot_deg, cfg.max_rot_deg))
    c, s = math.cos(theta), math.sin(theta)

    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    scale_shear = np.array([[sx, shx], [shy, sy]], dtype=np.float32)
    mat = rot @ scale_shear  # [2, 2]

    pts = pts @ mat.T
    keys = keys @ mat.T

    # 3. Random translation
    tx = rng.uniform(-cfg.max_translate, cfg.max_translate)
    ty = rng.uniform(-cfg.max_translate, cfg.max_translate)
    pts[:, 0] += 0.5 + tx
    pts[:, 1] += 0.5 + ty
    keys[:, 0] += 0.5 + tx
    keys[:, 1] += 0.5 + ty

    # Keep masked-out keys at zero
    keys[~mask] = 0.0

    # 4. Time reversal (also reverses target character sequence!)
    if allow_time_reverse and rng.random() < cfg.time_reverse_prob:
        pts = pts[::-1].copy()
        # Shift dt so dt[0] = 0 and dt[i] is duration between pts[i-1] and pts[i]
        if len(dt) > 1:
            rev_intervals = dt[1:][::-1]
            dt = np.concatenate([np.zeros(1, dtype=np.float32), rev_intervals])
        tgt = tgt[::-1].copy()

    return pts, dt, tgt, keys, mask


def randomize_sumire_layout(
    rng: np.random.Generator,
    include_hyphen_prob: float = 0.6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a randomized Sumire-like QWERTY layout for synthetic training."""
    include_hyphen = bool(rng.random() < include_hyphen_prob)
    layout = make_default_qwerty_layout(include_hyphen=include_hyphen)
    coords, mask = layout_dict_to_array(layout)

    # Simulate Sumire user customizations: aspect ratio, row stagger, one-handed offset
    sx = rng.uniform(0.85, 1.12)
    sy = rng.uniform(0.82, 1.18)
    tx = rng.uniform(-0.06, 0.06)
    ty = rng.uniform(-0.04, 0.04)

    coords[mask, 0] = (coords[mask, 0] - 0.5) * sx + 0.5 + tx
    coords[mask, 1] = (coords[mask, 1] - 0.5) * sy + 0.5 + ty

    # Slight row-level stagger perturbation (Android keyboard skins)
    for row_chars in (_ROW0, _ROW1, _ROW2):
        dx_row = rng.uniform(-0.015, 0.015)
        for ch in row_chars:
            idx = CHAR_TO_ID[ch] - 1
            coords[idx, 0] += dx_row

    coords[mask] = np.clip(coords[mask], 0.02, 0.98)
    return coords, mask


def encode_romaji(text: str) -> List[int]:
    """Encode lowercase ASCII romaji string into vocabulary IDs (1..27)."""
    ids: List[int] = []
    for ch in text.lower():
        if ch in CHAR_TO_ID:
            ids.append(CHAR_TO_ID[ch])
    return ids


def decode_romaji(ids: Sequence[int]) -> str:
    """Decode vocabulary IDs (ignoring 0/blank) back into romaji string."""
    return "".join(ID_TO_CHAR[int(i)] for i in ids if int(i) in ID_TO_CHAR)
