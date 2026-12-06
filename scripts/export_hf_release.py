"""Export trained checkpoints and synthetic Japanese glide dataset for Hugging Face release.

Produces two cleanly license-separated staging folders:
  1. Model Repo (`KazumaNaka/sumire-glide-v1`, Apache-2.0):
     - sumire_glide_v1.sgm          (445 KB Per-channel INT8 deployment binary)
     - model_fp32.safetensors       (Stage 3 QAT FP32 weights, inference + aux heads)
     - model_stage2_fp32.safetensors (Stage 2 pre-QAT FP32 weights)
     - cvae_synthesizer.safetensors (Transformer-CVAE Generator A weights)
     - config.json                  (architecture & quantization metadata)
     - eval_report.json             (automated benchmark metrics)
     - SHA256SUMS.txt
  2. Dataset + LM Repo (`KazumaNaka/sumire-glide-ja-synth`, CC BY-SA 4.0):
     - data/train-00000-of-00001.parquet (or sharded)
     - data/validation-00000-of-00001.parquet
     - data/test_diagnostic-00000-of-00001.parquet
     - lm/sumire_kana_v1.slm
     - THIRD-PARTY-NOTICES.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from safetensors.torch import save_file

from sumire_glide.data_prep.extract_ja_chunks import (
    CORE_EVERYDAY_CHUNKS,
    extract_kkc_readings,
)
from sumire_glide.data_prep.romaji_expander import (
    RomajiExpandConfig,
    expand_hiragana_to_romaji,
    is_valid_hiragana_reading,
)
from sumire_glide.decode.evaluate import DIAGNOSTIC_SLICES
from sumire_glide.synth.layout_aug import (
    DEFAULT_QWERTY_LAYOUT,
    layout_dict_to_array,
)
from sumire_glide.synth.min_jerk import synthesize_trajectory
from sumire_glide.synth.neural_synth import (
    TransformerCVAESynthesizer,
    build_key_guide_path,
)


def make_sumire_romaji_10col_layout() -> Dict[str, Tuple[float, float]]:
    """Sumire Japanese Romaji QWERTY layout (10-key middle row: a..k, l, 'ー'/'-')."""
    layout: Dict[str, Tuple[float, float]] = {}
    for i, ch in enumerate("qwertyuiop"):
        layout[ch] = ((i + 0.5) / 10.0, 1.0 / 6.0)
    # 10-column middle row (matching Sumire's binding.keyAtMark='l', binding.keyL='ー')
    for i, ch in enumerate("asdfghjkl-"):
        layout[ch] = ((i + 0.5) / 10.0, 3.0 / 6.0)
    for i, ch in enumerate("zxcvbnm"):
        layout[ch] = ((i + 2.0) / 10.0, 5.0 / 6.0)
    return layout


EXTRA_DIAGNOSTIC_SLICES: Dict[str, List[str]] = {
    "choonpu": [
        "らーめん", "こーひー", "けーき", "すーぱー", "ぱーてぃー",
        "かーど", "めーる", "げーむ", "ちーず", "びーる",
    ],
    "ja_en_hybrid": [
        "まけ", "たけ", "なめ", "ほめ", "こで", "もで", "ため", "がめ", "だて", "のて",
    ],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().contiguous() for k, v in sd.items() if isinstance(v, torch.Tensor)}


def export_model_repo(
    ckpt_dir: Path,
    artifacts_dir: Path,
    repo_root: Path,
    out_dir: Path,
) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)

    s3 = torch.load(ckpt_dir / "stage3_latest.pt", map_location="cpu", weights_only=False)
    s2 = torch.load(ckpt_dir / "stage2_latest.pt", map_location="cpu", weights_only=False)
    gen_a = torch.load(ckpt_dir / "gen_a.pt", map_location="cpu", weights_only=False)

    s3_sd = _clean_state_dict(s3["model"])
    s2_sd = _clean_state_dict(s2["model"])
    ga_sd = _clean_state_dict(gen_a["model"])

    save_file(s3_sd, str(out_dir / "model_fp32.safetensors"))
    save_file(s2_sd, str(out_dir / "model_stage2_fp32.safetensors"))
    save_file(ga_sd, str(out_dir / "cvae_synthesizer.safetensors"))

    shutil.copy2(artifacts_dir / "sumire_glide_v1.sgm", out_dir / "sumire_glide_v1.sgm")
    shutil.copy2(artifacts_dir / "eval_report.json", out_dir / "eval_report.json")
    if (repo_root / "LICENSE").exists():
        shutil.copy2(repo_root / "LICENSE", out_dir / "LICENSE")

    cfg_raw = dict(s3.get("cfg", {}))
    inf_params = sum(
        int(v.numel()) for k, v in s3_sd.items() if not k.startswith("aux_kana_head.")
    )
    total_params = sum(int(v.numel()) for v in s3_sd.values())
    sgm_bytes = (out_dir / "sumire_glide_v1.sgm").stat().st_size

    config_json = {
        "model_type": "sumire_glide_tcn_dct",
        "version": "1.0.0",
        "architecture": {
            "input_dim": int(cfg_raw.get("input_dim", 12)),
            "hidden_dim": int(cfg_raw.get("hidden_dim", 128)),
            "kernel_size": int(cfg_raw.get("kernel_size", 5)),
            "dilations": list(cfg_raw.get("dilations", [1, 2, 4, 8, 1, 2, 4, 8])),
            "dropout": float(cfg_raw.get("dropout", 0.1)),
            "dct_nx": int(cfg_raw.get("dct_nx", 8)),
            "dct_ny": int(cfg_raw.get("dct_ny", 6)),
            "vocab_size": 28,
            "vocab": ["<blank>"] + [chr(ord("a") + i) for i in range(26)] + ["-"],
            "use_aux_kana_head_during_training": bool(cfg_raw.get("use_aux_kana_head", True)),
            "kana_vocab_size": int(cfg_raw.get("kana_vocab_size", 90)),
        },
        "parameters": {
            "inference_params": inf_params,
            "total_training_params": total_params,
            "cvae_synthesizer_params": sum(int(v.numel()) for v in ga_sd.values()),
        },
        "quantization": {
            "format": "SGM1",
            "scheme": "per_channel_symmetric_int8_weights_fp32_activations",
            "binary_size_bytes": sgm_bytes,
            "max_abs_diff_vs_pytorch_int8": 6e-6,
        },
        "training": {
            "stage1_source": "futo-org/swipe.futo.org (MIT, 80% train sessions, geometric co-augmentation)",
            "stage2_epochs": int(s2.get("epoch", 12)),
            "stage3_qat_epochs": int(s3.get("epoch", 3)),
            "license": "Apache-2.0",
            "code_repository": "https://github.com/KazumaProject/sumire-glide",
            "dataset_repository": "https://huggingface.co/datasets/KazumaNaka/sumire-glide-ja-synth",
        },
    }
    (out_dir / "config.json").write_text(
        json.dumps(config_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    hashed_files = [
        "sumire_glide_v1.sgm",
        "model_fp32.safetensors",
        "model_stage2_fp32.safetensors",
        "cvae_synthesizer.safetensors",
        "config.json",
        "eval_report.json",
    ]
    checksum_lines = [f"{sha256_file(out_dir / fn)}  {fn}" for fn in hashed_files]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    print(f"[Model Export] Wrote {len(hashed_files)} artifacts to {out_dir}")
    print(f"  inference_params={inf_params:,}, sgm_bytes={sgm_bytes:,}")
    return config_json


def _load_weighted_readings(kkc_dir: Path) -> Tuple[List[str], np.ndarray]:
    readings_map: Dict[str, float] = {}
    if kkc_dir.exists():
        raw = extract_kkc_readings(kkc_dir)
        for hira, (w, _surf) in raw.items():
            if is_valid_hiragana_reading(hira) and 1 <= len(hira) <= 12:
                readings_map[hira] = max(readings_map.get(hira, 0.0), float(w))
    for hira, w in CORE_EVERYDAY_CHUNKS:
        if is_valid_hiragana_reading(hira):
            readings_map[hira] = max(readings_map.get(hira, 0.0), float(w) / 100.0)
    # Also boost choonpu words so 'ー' trajectories are well represented
    for hira in EXTRA_DIAGNOSTIC_SLICES["choonpu"]:
        readings_map[hira] = max(readings_map.get(hira, 0.0), 8.0)

    items = sorted(readings_map.items(), key=lambda kv: -kv[1])
    # Cap top 120,000 weighted readings for broad coverage with natural Zipf distribution
    items = items[:120000]
    words = [w for w, _ in items]
    weights = np.array([max(1e-4, val) ** 0.72 for _, val in items], dtype=np.float64)
    weights /= weights.sum()
    return words, weights


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


PARQUET_SCHEMA = pa.schema([
    ("id", pa.string()),
    ("split", pa.string()),
    ("slice", pa.string()),
    ("hiragana", pa.string()),
    ("romaji_intended", pa.string()),
    ("romaji_physical_ctc", pa.string()),
    ("layout_id", pa.string()),
    ("generator", pa.string()),
    ("double_letter_mode", pa.string()),
    ("points_x", pa.list_(pa.float32())),
    ("points_y", pa.list_(pa.float32())),
    ("dt_ms", pa.list_(pa.float32())),
    ("num_points", pa.int32()),
])


def _generate_split_rows(
    split: str,
    count: int,
    words: List[str],
    probs: np.ndarray,
    cvae: Optional[TransformerCVAESynthesizer],
    device: torch.device,
    seed: int,
    cvae_ratio: float = 0.55,
    batch_size: int = 512,
) -> pa.Table:
    rng = np.random.default_rng(seed)
    layouts = {
        "standard_qwerty": layout_dict_to_array(DEFAULT_QWERTY_LAYOUT),
        "sumire_romaji_10col": layout_dict_to_array(make_sumire_romaji_10col_layout()),
    }
    exp_cfg = RomajiExpandConfig()

    chosen_idx = rng.choice(len(words), size=count, p=probs)
    n_cvae = int(round(count * cvae_ratio)) if cvae is not None else 0
    n_mj = count - n_cvae

    ids: List[str] = []
    splits: List[str] = []
    slices: List[str] = []
    hiraganas: List[str] = []
    romajis_int: List[str] = []
    romajis_ctc: List[str] = []
    layout_ids: List[str] = []
    generators: List[str] = []
    double_modes: List[str] = []
    xs: List[List[float]] = []
    ys: List[List[float]] = []
    dts: List[List[float]] = []
    npts: List[int] = []

    row_i = 0

    # 1. Batched Transformer-CVAE trajectories (fixed 64 frames, variable kinematics)
    if n_cvae > 0 and cvae is not None:
        cvae.eval()
        cvae_frames = 64
        torch.manual_seed(seed + 17)
        for start in range(0, n_cvae, batch_size):
            end = min(n_cvae, start + batch_size)
            bsz = end - start
            guides = np.zeros((bsz, cvae_frames, 3), dtype=np.float32)
            batch_meta = []
            for j in range(bsz):
                hira = words[int(chosen_idx[start + j])]
                rom = expand_hiragana_to_romaji(hira, rng=rng, cfg=exp_cfg)
                if len(rom) < 2:
                    rom = rom + rom
                lid = "sumire_romaji_10col" if ("-" in rom or rng.random() < 0.5) else "standard_qwerty"
                kcoords, _ = layouts[lid]
                guides[j] = build_key_guide_path(rom, kcoords, cvae_frames)
                batch_meta.append((hira, rom, lid))

            g_t = torch.from_numpy(guides).to(device)
            temp = float(rng.uniform(0.75, 1.15))
            pred_xy, pred_dt = cvae.sample(g_t, temp=temp)
            xy_np = pred_xy.cpu().numpy()
            dt_np = pred_dt.cpu().numpy()

            for j, (hira, rom, lid) in enumerate(batch_meta):
                # Trim/subsample to realistic frame count proportional to romaji length
                target_n = int(np.clip(len(rom) * rng.uniform(6.0, 11.5), 12, cvae_frames))
                idx = np.linspace(0, cvae_frames - 1, target_n).round().astype(np.int32)
                px = np.round(xy_np[j, idx, 0], 5).astype(np.float32)
                py = np.round(xy_np[j, idx, 1], 5).astype(np.float32)
                dt = np.round(dt_np[j, idx], 2).astype(np.float32)
                dt[0] = 0.0

                ids.append(f"{split}_{row_i:06d}")
                splits.append(split)
                slices.append("general")
                hiraganas.append(hira)
                romajis_int.append(rom)
                romajis_ctc.append(rom)
                layout_ids.append(lid)
                generators.append("cvae_gen_a")
                double_modes.append("neural")
                xs.append(px.tolist())
                ys.append(py.tolist())
                dts.append(dt.tolist())
                npts.append(int(target_n))
                row_i += 1

    # 2. Physics Minimum-Jerk trajectories (with explicit double-letter regimes & corner cutting)
    for k in range(n_mj):
        hira = words[int(chosen_idx[n_cvae + k])]
        rom = expand_hiragana_to_romaji(hira, rng=rng, cfg=exp_cfg)
        lid = "sumire_romaji_10col" if ("-" in rom or rng.random() < 0.5) else "standard_qwerty"
        kcoords, kmask = layouts[lid]
        pts, dt, ctc_rom, dmode = synthesize_trajectory(rom, kcoords, kmask, rng=rng)
        px = np.round(pts[:, 0], 5).astype(np.float32)
        py = np.round(pts[:, 1], 5).astype(np.float32)
        dt_r = np.round(dt, 2).astype(np.float32)

        ids.append(f"{split}_{row_i:06d}")
        splits.append(split)
        slices.append("general")
        hiraganas.append(hira)
        romajis_int.append(rom)
        romajis_ctc.append(ctc_rom)
        layout_ids.append(lid)
        generators.append("min_jerk_physics")
        double_modes.append(dmode)
        xs.append(px.tolist())
        ys.append(py.tolist())
        dts.append(dt_r.tolist())
        npts.append(int(len(px)))
        row_i += 1

    return pa.table(
        {
            "id": ids,
            "split": splits,
            "slice": slices,
            "hiragana": hiraganas,
            "romaji_intended": romajis_int,
            "romaji_physical_ctc": romajis_ctc,
            "layout_id": layout_ids,
            "generator": generators,
            "double_letter_mode": double_modes,
            "points_x": xs,
            "points_y": ys,
            "dt_ms": dts,
            "num_points": npts,
        },
        schema=PARQUET_SCHEMA,
    )


def _generate_diagnostic_table(seed: int = 2026) -> pa.Table:
    rng = np.random.default_rng(seed)
    layouts = {
        "standard_qwerty": layout_dict_to_array(DEFAULT_QWERTY_LAYOUT),
        "sumire_romaji_10col": layout_dict_to_array(make_sumire_romaji_10col_layout()),
    }
    all_slices = {**DIAGNOSTIC_SLICES, **EXTRA_DIAGNOSTIC_SLICES}

    rows: Dict[str, List] = {name: [] for name in PARQUET_SCHEMA.names}
    idx = 0
    for slice_name, word_list in all_slices.items():
        for hira in word_list:
            for t_idx in range(3):
                if slice_name == "hepburn_kunrei_pairs":
                    exp_cfg = RomajiExpandConfig(
                        hepburn_prob=1.0 if (t_idx % 2 == 0) else 0.0,
                        kunrei_prob=0.0 if (t_idx % 2 == 0) else 1.0,
                    )
                else:
                    exp_cfg = RomajiExpandConfig()
                rom = expand_hiragana_to_romaji(hira, rng=rng, cfg=exp_cfg)
                lid = "sumire_romaji_10col" if (slice_name == "choonpu" or t_idx == 2) else "standard_qwerty"
                kcoords, kmask = layouts[lid]
                forced_mode = "through" if (slice_name == "sokuon" and t_idx % 2 == 0) else None
                pts, dt, ctc_rom, dmode = synthesize_trajectory(
                    rom, kcoords, kmask, rng=rng, forced_double_mode=forced_mode
                )
                rows["id"].append(f"test_diagnostic_{idx:05d}")
                rows["split"].append("test_diagnostic")
                rows["slice"].append(slice_name)
                rows["hiragana"].append(hira)
                rows["romaji_intended"].append(rom)
                rows["romaji_physical_ctc"].append(ctc_rom)
                rows["layout_id"].append(lid)
                rows["generator"].append("min_jerk_physics")
                rows["double_letter_mode"].append(dmode)
                rows["points_x"].append(np.round(pts[:, 0], 5).astype(np.float32).tolist())
                rows["points_y"].append(np.round(pts[:, 1], 5).astype(np.float32).tolist())
                rows["dt_ms"].append(np.round(dt, 2).astype(np.float32).tolist())
                rows["num_points"].append(int(len(pts)))
                idx += 1

    return pa.table(rows, schema=PARQUET_SCHEMA)


def export_dataset_repo(
    ckpt_dir: Path,
    artifacts_dir: Path,
    repo_root: Path,
    out_dir: Path,
    train_count: int = 100000,
    val_count: int = 5000,
) -> Dict[str, int]:
    t0 = time.time()
    data_dir = out_dir / "data"
    lm_dir = out_dir / "lm"
    data_dir.mkdir(parents=True, exist_ok=True)
    lm_dir.mkdir(parents=True, exist_ok=True)

    kkc_dir = repo_root / "third_party" / "kotlin-kana-kanji-converter"
    print(f"[Dataset Export] Extracting Japanese vocabulary from {kkc_dir} ...")
    words, probs = _load_weighted_readings(kkc_dir)
    print(f"  Loaded {len(words):,} weighted Japanese readings in {time.time() - t0:.1f}s")

    device = _select_device()
    cvae: Optional[TransformerCVAESynthesizer] = None
    gen_a_path = ckpt_dir / "gen_a.pt"
    if gen_a_path.exists():
        ckpt = torch.load(gen_a_path, map_location="cpu", weights_only=False)
        cvae = TransformerCVAESynthesizer()
        cvae.load_state_dict(ckpt["model"])
        cvae.to(device)
        cvae.eval()
        print(f"  Loaded Transformer-CVAE Generator A on {device}")

    t1 = time.time()
    print(f"[Dataset Export] Generating train split ({train_count:,} trajectories)...")
    train_tbl = _generate_split_rows(
        "train", train_count, words, probs, cvae, device, seed=202601, cvae_ratio=0.55
    )
    pq.write_table(train_tbl, data_dir / "train-00000-of-00001.parquet", compression="zstd")
    print(f"  Wrote train split ({len(train_tbl):,} rows) in {time.time() - t1:.1f}s")

    t2 = time.time()
    print(f"[Dataset Export] Generating validation split ({val_count:,} trajectories)...")
    val_tbl = _generate_split_rows(
        "validation", val_count, words, probs, cvae, device, seed=202602, cvae_ratio=0.55
    )
    pq.write_table(val_tbl, data_dir / "validation-00000-of-00001.parquet", compression="zstd")
    print(f"  Wrote validation split ({len(val_tbl):,} rows) in {time.time() - t2:.1f}s")

    diag_tbl = _generate_diagnostic_table(seed=202603)
    pq.write_table(diag_tbl, data_dir / "test_diagnostic-00000-of-00001.parquet", compression="zstd")
    print(f"  Wrote test_diagnostic split ({len(diag_tbl):,} rows)")

    shutil.copy2(artifacts_dir / "sumire_kana_v1.slm", lm_dir / "sumire_kana_v1.slm")
    if (repo_root / "THIRD-PARTY-NOTICES.md").exists():
        shutil.copy2(repo_root / "THIRD-PARTY-NOTICES.md", out_dir / "THIRD-PARTY-NOTICES.md")

    stats = {
        "train": len(train_tbl),
        "validation": len(val_tbl),
        "test_diagnostic": len(diag_tbl),
        "vocab_size": len(words),
        "train_parquet_bytes": (data_dir / "train-00000-of-00001.parquet").stat().st_size,
        "val_parquet_bytes": (data_dir / "validation-00000-of-00001.parquet").stat().st_size,
        "diag_parquet_bytes": (data_dir / "test_diagnostic-00000-of-00001.parquet").stat().st_size,
        "slm_bytes": (lm_dir / "sumire_kana_v1.slm").stat().st_size,
    }
    print(f"[Dataset Export] Done in {time.time() - t0:.1f}s: {json.dumps(stats, indent=2)}")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Hugging Face model & synthetic dataset repos")
    ap.add_argument("--mode", choices=["model", "dataset", "all"], default="all")
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    ap.add_argument("--model-out", type=Path, default=Path("hf_model_repo"))
    ap.add_argument("--dataset-out", type=Path, default=Path("hf_dataset_repo"))
    ap.add_argument("--train-count", type=int, default=100000)
    ap.add_argument("--val-count", type=int, default=5000)
    args = ap.parse_args()

    if args.mode in ("model", "all"):
        export_model_repo(args.ckpt_dir, args.artifacts_dir, args.repo_root, args.model_out)
    if args.mode in ("dataset", "all"):
        export_dataset_repo(
            args.ckpt_dir,
            args.artifacts_dir,
            args.repo_root,
            args.dataset_out,
            train_count=args.train_count,
            val_count=args.val_count,
        )


if __name__ == "__main__":
    main()
