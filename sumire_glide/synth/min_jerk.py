"""Physics-based Minimum-Jerk swipe trajectory synthesizer (Quinn & Zhai 2018 extended).

Key Japanese Romaji & iOS-QuickPath-specific behaviors modeled:
1. Three double-letter regimes ('tt', 'kk', 'pp', 'ss', 'nn', 'oo'):
   - straight_through (45%): finger passes key once with slight speed dip;
     CTC target collapses the doubled letter to a single char so the encoder stays
     geometrically faithful while the decoder handles sokuon/hatsuon rescue!
   - dwell (35%): finger briefly pauses/slows around the key center (40-90 ms);
     CTC target retains the doubled letter.
   - micro_loop (20%): iOS-style small outward elliptical loop (0.4-0.7 key width);
     CTC target retains the doubled letter.
2. Corner-cutting on obtuse/collinear intermediate keys.
3. Fitts-law segment timing + minimum-jerk 5th-order polynomial smooth kinematics.
4. Realistic touchscreen sampling rates (60/90/120 Hz) + jitter + touchdown/liftoff hooks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from sumire_glide.synth.layout_aug import CHAR_TO_ID, encode_romaji


@dataclass
class MinJerkConfig:
    # Via-point spatial noise (anisotropic: vertical error > horizontal error on mobile)
    sigma_x_range: Tuple[float, float] = (0.014, 0.042)
    sigma_y_range: Tuple[float, float] = (0.022, 0.062)
    global_bias_std: float = 0.020

    # Double-letter regime probabilities (must sum to 1.0)
    double_through_prob: float = 0.45
    double_dwell_prob: float = 0.35
    double_loop_prob: float = 0.20

    # Corner-cutting strength on collinear / obtuse middle keys
    corner_cut_prob: float = 0.70
    corner_cut_alpha_range: Tuple[float, float] = (0.10, 0.42)

    # Fitts timing parameters (ms) & user speed multiplier
    fitts_base_ms: float = 55.0
    fitts_slope_ms: float = 65.0
    speed_mult_range: Tuple[float, float] = (0.60, 1.55)

    # Sampling rates (Hz)
    sample_rates_hz: Tuple[float, ...] = (60.0, 90.0, 120.0)
    dt_jitter_frac: float = 0.14
    sensor_noise_std: float = 0.004


def _min_jerk_profile(s: np.ndarray) -> np.ndarray:
    """5th-order minimum-jerk polynomial: 10s^3 - 15s^4 + 6s^5 on s in [0, 1]."""
    s2 = s * s
    s3 = s2 * s
    return s3 * (10.0 + s * (-15.0 + 6.0 * s))


def _catmull_rom_eval(
    ctrl_pts: np.ndarray,
    seg_durations_ms: np.ndarray,
    sample_times_ms: np.ndarray,
) -> np.ndarray:
    """Evaluate smooth minimum-jerk-timed centripetal Catmull-Rom spline through ctrl_pts."""
    n = len(ctrl_pts)
    if n == 1:
        return np.repeat(ctrl_pts, len(sample_times_ms), axis=0)

    cum_t = np.concatenate([[0.0], np.cumsum(seg_durations_ms)])
    total_t = cum_t[-1]
    out = np.zeros((len(sample_times_ms), 2), dtype=np.float32)

    # Pad endpoints for Catmull-Rom boundary tangents
    padded = np.vstack([
        2.0 * ctrl_pts[0] - ctrl_pts[1],
        ctrl_pts,
        2.0 * ctrl_pts[-1] - ctrl_pts[-2],
    ])

    seg_idx = np.searchsorted(cum_t, sample_times_ms, side="right") - 1
    seg_idx = np.clip(seg_idx, 0, n - 2)

    t0 = cum_t[seg_idx]
    dur = np.maximum(seg_durations_ms[seg_idx], 1e-3)
    u_lin = np.clip((sample_times_ms - t0) / dur, 0.0, 1.0)

    # Blend linear spline parameter with minimum-jerk velocity profile
    # (stronger ease-in at stroke start & ease-out at stroke end, smoother flow mid-stroke)
    mj = _min_jerk_profile(u_lin)
    is_boundary = (seg_idx == 0) | (seg_idx == n - 2)
    u = np.where(is_boundary, 0.65 * mj + 0.35 * u_lin, 0.35 * mj + 0.65 * u_lin)

    p0 = padded[seg_idx]
    p1 = padded[seg_idx + 1]
    p2 = padded[seg_idx + 2]
    p3 = padded[seg_idx + 3]

    u = u[:, None]
    u2 = u * u
    u3 = u2 * u

    # Standard Catmull-Rom with tension=0.5
    out = 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
    )
    if total_t <= 0:
        out[:] = ctrl_pts[0]
    return out.astype(np.float32)


def synthesize_trajectory(
    romaji: str,
    key_coords: np.ndarray,
    key_mask: np.ndarray,
    rng: np.random.Generator,
    cfg: Optional[MinJerkConfig] = None,
    forced_double_mode: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, str, str]:
    """Synthesize a realistic mobile swipe trajectory for a Romaji string.

    Args:
        romaji: Target Romaji string (lowercase a-z, '-').
        key_coords: [27, 2] normalized key centers.
        key_mask: [27] boolean mask of available keys.
        rng: NumPy random generator.
        cfg: Optional synthesis parameters.
        forced_double_mode: Optional override ('through', 'dwell', 'loop') for eval slices.

    Returns:
        points_xy: [T, 2] float32 touch coordinates.
        dt_ms: [T] float32 inter-frame time deltas (dt_ms[0] = 0.0).
        ctc_romaji: Romaji string matching the *physical* trajectory (with straight-through
                    double letters collapsed to single letters so CTC stays geometrically faithful).
        double_mode_used: 'none' | 'through' | 'dwell' | 'loop'.
    """
    cfg = cfg or MinJerkConfig()

    # Keep only characters present on the active layout
    valid_chars = [ch for ch in romaji.lower() if ch in CHAR_TO_ID and key_mask[CHAR_TO_ID[ch] - 1]]
    if len(valid_chars) < 2:
        # Pad degenerate 1-char input with slight micro-drag
        ch = valid_chars[0] if valid_chars else "a"
        c = key_coords[CHAR_TO_ID[ch] - 1]
        pts = np.stack([c, c + rng.normal(0.0, 0.01, size=2)], axis=0).astype(np.float32)
        dt = np.array([0.0, 40.0], dtype=np.float32)
        return pts, dt, ch, "none"

    sigma_x = rng.uniform(*cfg.sigma_x_range)
    sigma_y = rng.uniform(*cfg.sigma_y_range)
    global_bias = rng.normal(0.0, cfg.global_bias_std, size=2).astype(np.float32)
    speed_mult = rng.uniform(*cfg.speed_mult_range)

    # Decide double-letter mode for this swipe
    has_double = any(valid_chars[i] == valid_chars[i - 1] for i in range(1, len(valid_chars)))
    if not has_double:
        double_mode = "none"
    elif forced_double_mode in ("through", "dwell", "loop"):
        double_mode = forced_double_mode
    else:
        r = rng.random()
        if r < cfg.double_through_prob:
            double_mode = "through"
        elif r < cfg.double_through_prob + cfg.double_dwell_prob:
            double_mode = "dwell"
        else:
            double_mode = "loop"

    # Build control points, segment durations, and geometrically faithful CTC target string
    ctrl_pts: List[np.ndarray] = []
    seg_durs: List[float] = []
    ctc_chars: List[str] = []

    def noisy_key_pt(ch: str) -> np.ndarray:
        base = key_coords[CHAR_TO_ID[ch] - 1]
        noise = np.array([rng.normal(0.0, sigma_x), rng.normal(0.0, sigma_y)], dtype=np.float32)
        return base + global_bias + noise

    i = 0
    while i < len(valid_chars):
        ch = valid_chars[i]
        pt = noisy_key_pt(ch)

        if i > 0 and ch == valid_chars[i - 1]:
            if double_mode == "through":
                # Straight pass-through: do NOT add second control point; slightly slow previous segment
                if seg_durs:
                    seg_durs[-1] *= rng.uniform(1.05, 1.25)
                i += 1
                continue
            elif double_mode == "dwell":
                # Micro-dwell near the same key center (40-95 ms)
                dwell_pt = ctrl_pts[-1] + rng.normal(0.0, 0.008, size=2).astype(np.float32)
                ctrl_pts.append(dwell_pt)
                seg_durs.append(float(rng.uniform(40.0, 95.0) * speed_mult))
                ctc_chars.append(ch)
                i += 1
                continue
            elif double_mode == "loop":
                # iOS-style small outward elliptical loop around key center
                center = ctrl_pts[-1]
                # Pick outward direction (away from center of keyboard or random angle)
                angle = math.atan2(center[1] - 0.5, center[0] - 0.5) + rng.uniform(-0.9, 0.9)
                rx = rng.uniform(0.035, 0.065)
                ry = rng.uniform(0.040, 0.075)
                apex = center + np.array([math.cos(angle) * rx, math.sin(angle) * ry], dtype=np.float32)
                return_pt = center + rng.normal(0.0, 0.012, size=2).astype(np.float32)
                ctrl_pts.append(apex)
                seg_durs.append(float(rng.uniform(45.0, 75.0) * speed_mult))
                ctrl_pts.append(return_pt)
                seg_durs.append(float(rng.uniform(45.0, 75.0) * speed_mult))
                ctc_chars.append(ch)
                i += 1
                continue

        if ctrl_pts:
            dist = float(np.linalg.norm(pt - ctrl_pts[-1]))
            # Fitts-law style duration
            dur = (cfg.fitts_base_ms + cfg.fitts_slope_ms * math.log2(1.0 + dist / 0.09)) * speed_mult
            dur *= rng.uniform(0.82, 1.22)
            seg_durs.append(float(max(dur, 22.0)))

        ctrl_pts.append(pt)
        ctc_chars.append(ch)
        i += 1

    ctrl_arr = np.stack(ctrl_pts, axis=0).astype(np.float32)
    dur_arr = np.array(seg_durs, dtype=np.float32)

    # Corner-cutting on obtuse interior vertices (models fast human sliding)
    if len(ctrl_arr) >= 3 and rng.random() < cfg.corner_cut_prob:
        cut_arr = ctrl_arr.copy()
        for k in range(1, len(ctrl_arr) - 1):
            v1 = ctrl_arr[k] - ctrl_arr[k - 1]
            v2 = ctrl_arr[k + 1] - ctrl_arr[k]
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            if n1 > 1e-3 and n2 > 1e-3:
                cos_ang = float(np.dot(v1, v2) / (n1 * n2))
                # Only cut corners when the path doesn't reverse sharply (cos_ang > -0.2)
                if cos_ang > -0.2:
                    alpha = rng.uniform(*cfg.corner_cut_alpha_range) * max(0.25, (cos_ang + 0.2) / 1.2)
                    midpoint = 0.5 * (ctrl_arr[k - 1] + ctrl_arr[k + 1])
                    cut_arr[k] = (1.0 - alpha) * ctrl_arr[k] + alpha * midpoint
        ctrl_arr = cut_arr

    # Sample trajectory at realistic mobile touchscreen frequency with jitter
    hz = float(rng.choice(cfg.sample_rates_hz))
    base_dt = 1000.0 / hz
    total_ms = float(dur_arr.sum())
    n_samples = max(4, min(300, int(round(total_ms / base_dt)) + 1))

    # Build jittered sample timestamps
    if n_samples > 2:
        raw_dts = base_dt * (1.0 + rng.uniform(-cfg.dt_jitter_frac, cfg.dt_jitter_frac, size=n_samples - 1))
        raw_dts = np.clip(raw_dts, 4.0, 45.0)
        sample_times = np.concatenate([[0.0], np.cumsum(raw_dts)])
        sample_times = sample_times * (total_ms / max(sample_times[-1], 1e-3))
    else:
        sample_times = np.linspace(0.0, total_ms, n_samples)

    pts_xy = _catmull_rom_eval(ctrl_arr, dur_arr, sample_times)

    # Add fine touchscreen sensor noise + slight touchdown/liftoff hook artifacts
    pts_xy += rng.normal(0.0, cfg.sensor_noise_std, size=pts_xy.shape).astype(np.float32)
    if len(pts_xy) >= 4:
        if rng.random() < 0.35:
            pts_xy[0] += rng.normal(0.0, 0.012, size=2).astype(np.float32)
        if rng.random() < 0.35:
            pts_xy[-1] += rng.normal(0.0, 0.015, size=2).astype(np.float32)

    dt_ms = np.zeros(len(sample_times), dtype=np.float32)
    if len(sample_times) > 1:
        dt_ms[1:] = np.diff(sample_times).astype(np.float32)

    return pts_xy, dt_ms, "".join(ctc_chars), double_mode


def synthesize_sample_ids(
    romaji: str,
    key_coords: np.ndarray,
    key_mask: np.ndarray,
    rng: np.random.Generator,
    cfg: Optional[MinJerkConfig] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convenience wrapper returning (points_xy, dt_ms, ctc_target_ids)."""
    pts, dt, ctc_str, _ = synthesize_trajectory(romaji, key_coords, key_mask, rng, cfg)
    return pts, dt, np.array(encode_romaji(ctc_str), dtype=np.int64)
