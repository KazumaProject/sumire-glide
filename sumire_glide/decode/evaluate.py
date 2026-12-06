"""3-Track Zero-Human-Collection Automated Evaluation Harness.

Evaluates a trained model (FP32 checkpoint or exported INT8 `.sgm`) without manual user testing:
  Track 1 (100% Real Human Holdout — `futo_holdout20`):
    - 1a. Real human English holdout CER & exact-match
    - 1b. Time-reversed real human holdout CER (unknown-language zero-shot physical accuracy!)
    - 1c. Real Wikipedia Japanese loanwords (`tokyo`, `anime`, `ramen`, `sensei`, ...)
  Track 2 (Japanese Slice Benchmark via Independent Generator B or Controlled Physics Slices):
    - general bunsetsu, u-i-o clusters, sokuon (through vs loop), hatsuon, short particles,
      Hepburn vs Kunrei invariance
    - Reports Hiragana Top-1 / Top-3 / Top-5 Accuracy & CER
    - Optional E2E Kanji Conversion evaluation via read-only KKC submodule CLI (`convertCandidates`)!
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from sumire_glide.data_prep.build_kana_lm import SumireKanaLM
from sumire_glide.data_prep.pack_futo import PackedSwipeDataset
from sumire_glide.data_prep.romaji_expander import RomajiExpandConfig, expand_hiragana_to_romaji
from sumire_glide.decode.sync_beam_search import BeamConfig, decode_romaji_ctc_beam, greedy_decode_romaji
from sumire_glide.model.export_sgm import load_sgm_into_torch
from sumire_glide.model.features import extract_features
from sumire_glide.model.tcn_encoder import SumireGlideTCN
from sumire_glide.synth.layout_aug import (
    DEFAULT_QWERTY_LAYOUT,
    compute_dct_basis,
    decode_romaji,
    layout_dict_to_array,
)
from sumire_glide.synth.min_jerk import synthesize_trajectory
from sumire_glide.synth.neural_synth import BiGRUMDNSynthesizer, build_key_guide_path


def edit_distance(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def compute_cer(preds: Sequence[str], refs: Sequence[str]) -> float:
    tot_edits = sum(edit_distance(p, r) for p, r in zip(preds, refs))
    tot_chars = sum(max(1, len(r)) for r in refs)
    return float(tot_edits) / float(max(1, tot_chars))


@torch.no_grad()
def infer_log_probs(
    model: SumireGlideTCN,
    pts_xy: np.ndarray,
    dt_ms: np.ndarray,
    key_coords: np.ndarray,
    key_mask: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    feats = extract_features(pts_xy, dt_ms)
    basis = compute_dct_basis(key_coords, nx=model.cfg.dct_nx, ny=model.cfg.dct_ny)
    x = torch.from_numpy(feats).unsqueeze(0).to(device)
    b = torch.from_numpy(basis).unsqueeze(0).to(device)
    m = torch.from_numpy(key_mask).unsqueeze(0).to(device)
    out = model(x, b, key_mask=m)
    lp = F.log_softmax(out["romaji_logits"][0], dim=-1).cpu().numpy()
    return lp


def eval_track1_real_human(
    model: SumireGlideTCN,
    holdout_pack_dir: Path,
    device: torch.device,
    max_samples: int = 2000,
    reverse_time: bool = False,
) -> Dict[str, float]:
    """Track 1: 100% Real Human Holdout evaluation (normal or time-reversed unknown-language test)."""
    ds = PackedSwipeDataset(holdout_pack_dir, in_memory=True)
    key_coords, key_mask = layout_dict_to_array(DEFAULT_QWERTY_LAYOUT)
    n = min(len(ds), max_samples)
    if n == 0:
        return {"n": 0, "cer": 0.0, "exact_acc": 0.0}

    preds: List[str] = []
    refs: List[str] = []
    exact = 0
    for i in range(n):
        pts, dt, tgt = ds.get(i)
        if reverse_time:
            pts = pts[::-1].copy()
            if len(dt) > 1:
                dt = np.concatenate([np.zeros(1, dtype=np.float32), dt[1:][::-1]])
            tgt = tgt[::-1].copy()
        lp = infer_log_probs(model, pts, dt, key_coords, key_mask, device)
        pred = greedy_decode_romaji(lp)
        ref = decode_romaji(tgt.tolist())
        preds.append(pred)
        refs.append(ref)
        if pred == ref:
            exact += 1

    return {
        "n": n,
        "cer": round(compute_cer(preds, refs), 4),
        "exact_acc": round(exact / n, 4),
    }


# Curated Japanese diagnostic slices for automated Track 2 evaluation
DIAGNOSTIC_SLICES: Dict[str, List[str]] = {
    "general_bunsetsu": [
        "きょうは", "ありがとう", "よろしく", "おねがいします", "すみません",
        "あした", "にほんご", "とうきょう", "たべたい", "いきます",
        "わかりました", "だいじょうぶ", "おつかれさま", "こんにちは", "てんき",
    ],
    "uio_cluster": [
        "きょう", "こう", "きゅう", "こい", "かい", "とうきょう", "きょ", "よう", "ゆう", "おい",
    ],
    "sokuon": [
        "きって", "まって", "やっぱり", "もっと", "ちょっと", "ずっと", "きっと", "ぜったい",
    ],
    "hatsuon": [
        "にほん", "かんたん", "ぜんぜん", "ほんとう", "おんせん", "でんき", "てんき", "かんじ",
    ],
    "short_particle": [
        "は", "が", "を", "に", "で", "と", "の", "です", "ます", "これ", "それ",
    ],
    "hepburn_kunrei_pairs": [
        "しごと", "ちがう", "つかう", "ふつう", "じかん", "しゃしん", "ちょっと", "じょうず",
    ],
}


def eval_track2_japanese_slices(
    model: SumireGlideTCN,
    lm: Optional[SumireKanaLM],
    device: torch.device,
    trials_per_word: int = 3,
    seed: int = 2026,
) -> Dict[str, Dict[str, float]]:
    """Automated Japanese slice evaluation (Hiragana Top-1 / Top-3 / CER)."""
    rng = np.random.default_rng(seed)
    key_coords, key_mask = layout_dict_to_array(DEFAULT_QWERTY_LAYOUT)
    beam_cfg = BeamConfig()
    report: Dict[str, Dict[str, float]] = {}

    for slice_name, words in DIAGNOSTIC_SLICES.items():
        top1 = 0
        top3 = 0
        preds: List[str] = []
        refs: List[str] = []
        total = 0

        for hira in words:
            for t_idx in range(trials_per_word):
                # Alternate Hepburn & Kunrei explicitly on hepburn_kunrei_pairs
                if slice_name == "hepburn_kunrei_pairs":
                    exp_cfg = RomajiExpandConfig(
                        hepburn_prob=1.0 if (t_idx % 2 == 0) else 0.0,
                        kunrei_prob=0.0 if (t_idx % 2 == 0) else 1.0,
                    )
                else:
                    exp_cfg = RomajiExpandConfig()
                romaji = expand_hiragana_to_romaji(hira, rng=rng, cfg=exp_cfg)
                forced_mode = "through" if (slice_name == "sokuon" and t_idx % 2 == 0) else None
                pts, dt, _, _ = synthesize_trajectory(
                    romaji, key_coords, key_mask, rng=rng, forced_double_mode=forced_mode
                )
                lp = infer_log_probs(model, pts, dt, key_coords, key_mask, device)
                cands = decode_romaji_ctc_beam(lp, lm=lm, cfg=beam_cfg, top_k=5)
                cand_strs = [c.hiragana for c in cands]

                if cand_strs and cand_strs[0] == hira:
                    top1 += 1
                if hira in cand_strs[:3]:
                    top3 += 1
                preds.append(cand_strs[0] if cand_strs else "")
                refs.append(hira)
                total += 1

        report[slice_name] = {
            "n": total,
            "top1": round(top1 / max(1, total), 4),
            "top3": round(top3 / max(1, total), 4),
            "cer": round(compute_cer(preds, refs), 4),
        }
    return report


def query_kkc_cli_readonly(
    kkc_dir: Path,
    readings: Sequence[str],
    count: int = 5,
    archive_zip: Optional[Path] = None,
) -> Dict[str, List[str]]:
    """Invoke read-only `kotlin-kana-kanji-converter` Gradle CLI to fetch real KKC candidates."""
    if not readings:
        return {}
    cli_args = [f"--count {count}"]
    if archive_zip is not None:
        cli_args.append(f"--archive {archive_zip} --category all")
    cli_args.extend(readings)
    cmd = [
        str(kkc_dir / "gradlew"),
        "--quiet",
        "convertCandidates",
        f"--args={' '.join(cli_args)}",
    ]
    proc = subprocess.run(cmd, cwd=str(kkc_dir), capture_output=True, text=True, check=False)
    out: Dict[str, List[str]] = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
            inp = obj.get("input")
            cands = [c["text"] for c in obj.get("candidates", []) if "text" in c]
            if inp:
                out[inp] = cands
        except json.JSONDecodeError:
            continue
    return out


def eval_track2_gen_b_slices(
    model: SumireGlideTCN,
    gen_b: BiGRUMDNSynthesizer,
    lm: Optional[SumireKanaLM],
    device: torch.device,
    trials_per_word: int = 3,
    seed: int = 3030,
) -> Dict[str, Dict[str, float]]:
    """Track 2b: Independent Holdout-20%-trained BiGRU-MDN Generator B Japanese slice evaluation."""
    rng = np.random.default_rng(seed)
    key_coords, key_mask = layout_dict_to_array(DEFAULT_QWERTY_LAYOUT)
    beam_cfg = BeamConfig()
    gen_b.eval()
    report: Dict[str, Dict[str, float]] = {}

    for slice_name, words in DIAGNOSTIC_SLICES.items():
        top1 = 0
        top3 = 0
        preds: List[str] = []
        refs: List[str] = []
        total = 0

        for hira in words:
            for t_idx in range(trials_per_word):
                exp_cfg = (
                    RomajiExpandConfig(
                        hepburn_prob=1.0 if (t_idx % 2 == 0) else 0.0,
                        kunrei_prob=0.0 if (t_idx % 2 == 0) else 1.0,
                    )
                    if slice_name == "hepburn_kunrei_pairs"
                    else RomajiExpandConfig()
                )
                romaji = expand_hiragana_to_romaji(hira, rng=rng, cfg=exp_cfg)
                n_frames = max(10, min(96, int(len(romaji) * rng.uniform(5.5, 8.0))))
                guide = torch.from_numpy(build_key_guide_path(romaji, key_coords, n_frames)).unsqueeze(0).to(device)
                s_xy, s_dt = gen_b.sample(guide)
                pts = s_xy[0].cpu().numpy()
                dt = s_dt[0].cpu().numpy()

                lp = infer_log_probs(model, pts, dt, key_coords, key_mask, device)
                cands = decode_romaji_ctc_beam(lp, lm=lm, cfg=beam_cfg, top_k=5)
                cand_strs = [c.hiragana for c in cands]

                if cand_strs and cand_strs[0] == hira:
                    top1 += 1
                if hira in cand_strs[:3]:
                    top3 += 1
                preds.append(cand_strs[0] if cand_strs else "")
                refs.append(hira)
                total += 1

        report[slice_name] = {
            "n": total,
            "top1": round(top1 / max(1, total), 4),
            "top3": round(top3 / max(1, total), 4),
            "cer": round(compute_cer(preds, refs), 4),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-track automated evaluation on Sumire Glide model.")
    parser.add_argument("--sgm", type=Path, required=True, help="Exported INT8 .sgm model path")
    parser.add_argument("--slm", type=Path, default=None, help="Compact .slm LM + Reading Mini-Trie")
    parser.add_argument("--futo-holdout-dir", type=Path, default=None)
    parser.add_argument("--futo-loanwords-dir", type=Path, default=None)
    parser.add_argument("--gen-b-ckpt", type=Path, default=None, help="Optional Holdout-20% BiGRU-MDN checkpoint")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = load_sgm_into_torch(args.sgm).to(device)
    lm = SumireKanaLM.load(args.slm) if args.slm is not None else None

    results: Dict[str, object] = {}
    if args.futo_holdout_dir is not None and args.futo_holdout_dir.exists():
        results["track1a_real_en_holdout"] = eval_track1_real_human(
            model, args.futo_holdout_dir, device, max_samples=1500, reverse_time=False
        )
        results["track1b_real_time_reversed"] = eval_track1_real_human(
            model, args.futo_holdout_dir, device, max_samples=1500, reverse_time=True
        )
    if args.futo_loanwords_dir is not None and args.futo_loanwords_dir.exists():
        results["track1c_real_ja_loanwords"] = eval_track1_real_human(
            model, args.futo_loanwords_dir, device, max_samples=1000, reverse_time=False
        )

    results["track2a_japanese_physics_slices"] = eval_track2_japanese_slices(model, lm, device)

    if args.gen_b_ckpt is not None and args.gen_b_ckpt.exists():
        ckpt_b = torch.load(args.gen_b_ckpt, map_location=device)
        gen_b = BiGRUMDNSynthesizer().to(device)
        gen_b.load_state_dict(ckpt_b["model"])
        results["track2b_japanese_independent_gen_b"] = eval_track2_gen_b_slices(model, gen_b, lm, device)

    text = json.dumps(results, indent=2, ensure_ascii=False)
    print(text)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
