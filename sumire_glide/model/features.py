"""Time-uniform resampling and 12-dim kinematic feature extraction.

Designed to be simple, deterministic, and bit-for-bit reproducible in the
Sumire Lite C++20/NEON inference kernel:
- Uniform time resampling at 12 ms (capped at max_frames=160) so dwell cues
  for Japanese sokuon ('っ') and 'nn' are preserved.
- 12 per-frame features:
  [x, y, dx, dy, speed, log1p(dt_sec*100), ax, ay, cos_dtheta, sin_dtheta, is_start, is_end]
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

FEATURE_DIM = 12
DEFAULT_RESAMPLE_DT_MS = 12.0
DEFAULT_MAX_FRAMES = 160


def resample_trajectory(
    points_xy: np.ndarray,
    dt_ms: np.ndarray,
    resample_dt_ms: float = DEFAULT_RESAMPLE_DT_MS,
    max_frames: int = DEFAULT_MAX_FRAMES,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resample raw (x, y, dt_ms) trajectory onto uniform time grid preserving dwell."""
    pts = np.asarray(points_xy, dtype=np.float32)
    dt = np.asarray(dt_ms, dtype=np.float32)
    n = len(pts)
    if n == 0:
        return np.zeros((2, 2), dtype=np.float32), np.array([0.0, resample_dt_ms], dtype=np.float32)
    if n == 1:
        return np.repeat(pts, 2, axis=0), np.array([0.0, resample_dt_ms], dtype=np.float32)

    dt_clean = np.clip(dt, 0.0, 500.0)
    dt_clean[0] = 0.0
    # Guarantee strictly increasing timestamps for linear interpolation
    dt_clean[1:] = np.maximum(dt_clean[1:], 0.5)
    cum_t = np.cumsum(dt_clean)
    total_t = float(cum_t[-1])

    if total_t <= 1e-3:
        return pts[:max_frames].copy(), dt_clean[:max_frames].copy()

    n_out = int(round(total_t / resample_dt_ms)) + 1
    n_out = max(4, min(max_frames, n_out))
    target_t = np.linspace(0.0, total_t, n_out, dtype=np.float32)

    rx = np.interp(target_t, cum_t, pts[:, 0]).astype(np.float32)
    ry = np.interp(target_t, cum_t, pts[:, 1]).astype(np.float32)
    out_xy = np.stack([rx, ry], axis=-1)

    out_dt = np.zeros(n_out, dtype=np.float32)
    out_dt[1:] = np.diff(target_t)
    return out_xy, out_dt


def extract_features(
    points_xy: np.ndarray,
    dt_ms: np.ndarray,
    resample_dt_ms: float = DEFAULT_RESAMPLE_DT_MS,
    max_frames: int = DEFAULT_MAX_FRAMES,
) -> np.ndarray:
    """Extract [T, 12] float32 kinematic feature sequence from raw touch points."""
    xy, dt = resample_trajectory(points_xy, dt_ms, resample_dt_ms=resample_dt_ms, max_frames=max_frames)
    t_len = len(xy)
    feats = np.zeros((t_len, FEATURE_DIM), dtype=np.float32)

    # 0, 1: Normalized position
    feats[:, 0] = xy[:, 0]
    feats[:, 1] = xy[:, 1]

    # 2, 3: First-order displacement (dx, dy)
    dx = np.zeros(t_len, dtype=np.float32)
    dy = np.zeros(t_len, dtype=np.float32)
    dx[1:] = xy[1:, 0] - xy[:-1, 0]
    dy[1:] = xy[1:, 1] - xy[:-1, 1]
    feats[:, 2] = dx * 10.0
    feats[:, 3] = dy * 10.0

    # 4, 5: Speed (normalized units / sec, scaled) & log(1 + dt_ms / 10)
    dt_sec = np.maximum(dt / 1000.0, 1e-3)
    step_dist = np.sqrt(dx * dx + dy * dy + 1e-12)
    speed = np.zeros(t_len, dtype=np.float32)
    speed[1:] = np.clip(step_dist[1:] / dt_sec[1:], 0.0, 15.0) / 5.0
    feats[:, 4] = speed
    feats[:, 5] = np.log1p(dt / 10.0)

    # 6, 7: Second-order acceleration (ax, ay)
    ax = np.zeros(t_len, dtype=np.float32)
    ay = np.zeros(t_len, dtype=np.float32)
    if t_len >= 3:
        ax[2:] = (dx[2:] - dx[1:-1]) * 10.0
        ay[2:] = (dy[2:] - dy[1:-1]) * 10.0
    feats[:, 6] = np.clip(ax, -5.0, 5.0)
    feats[:, 7] = np.clip(ay, -5.0, 5.0)

    # 8, 9: Turning angle (cos_dtheta, sin_dtheta) — detects corners & micro-loops!
    cos_dt = np.ones(t_len, dtype=np.float32)
    sin_dt = np.zeros(t_len, dtype=np.float32)
    if t_len >= 3:
        v1x, v1y = dx[1:-1], dy[1:-1]
        v2x, v2y = dx[2:], dy[2:]
        n1 = np.sqrt(v1x * v1x + v1y * v1y)
        n2 = np.sqrt(v2x * v2x + v2y * v2y)
        denom = n1 * n2
        valid = denom > 1e-6
        dot = v1x * v2x + v1y * v2y
        cross = v1x * v2y - v1y * v2x
        cos_dt[2:] = np.where(valid, np.clip(dot / np.maximum(denom, 1e-6), -1.0, 1.0), 1.0)
        sin_dt[2:] = np.where(valid, np.clip(cross / np.maximum(denom, 1e-6), -1.0, 1.0), 0.0)
    feats[:, 8] = cos_dt
    feats[:, 9] = sin_dt

    # 10, 11: Start / end boundary anchors (critical for 2-char Japanese particles!)
    feats[0, 10] = 1.0
    feats[-1, 11] = 1.0

    return feats
