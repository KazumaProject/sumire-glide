"""Resumable PyTorch training pipeline for Sumire Lite 1D-TCN + 2D-DCT Spectral Encoder.

Supports:
  - Stage 1 (`--stage 1`): Language-agnostic motor physics pretraining on real human swipes
    (`futo_train80` with geometric Co-Augmentation: flips, rotation, scale, shear, time-reversal).
  - Stage 2 (`--stage 2`): 4-way Japanese hybrid training (on-the-fly Minimum-Jerk +
    optional Neural Synthesizer A pack + real FUTO Co-Aug replay + Multi-Task Hiragana CTC).
  - Stage 3 (`--stage 3`): Fine-tuning with INT8 fake-quantization (QAT) & `.sgm` export.

Runs seamlessly on:
  - Google Colab L4 / A100 (CUDA AMP bf16/fp16, fast DataLoader workers)
  - Mac M2 24GB (MPS or CPU)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from sumire_glide.data_prep.pack_futo import PackedSwipeDataset
from sumire_glide.data_prep.romaji_expander import (
    RomajiExpandConfig,
    encode_hiragana,
    expand_hiragana_to_romaji,
)
from sumire_glide.model.export_sgm import export_sgm
from sumire_glide.model.features import DEFAULT_MAX_FRAMES, extract_features
from sumire_glide.model.tcn_encoder import SumireGlideTCN, TCNConfig
from sumire_glide.synth.layout_aug import (
    CoAugConfig,
    DEFAULT_QWERTY_LAYOUT,
    apply_co_augmentation,
    compute_dct_basis,
    encode_romaji,
    layout_dict_to_array,
    randomize_sumire_layout,
)
from sumire_glide.synth.min_jerk import MinJerkConfig, synthesize_trajectory


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class FutoCoAugDataset(Dataset):
    """Stage 1 dataset: real human swipes from futo_train80 with layout-destroying Co-Augmentation."""

    def __init__(
        self,
        pack_dir: Path,
        dct_nx: int = 8,
        dct_ny: int = 6,
        co_aug: bool = True,
        seed: int = 42,
    ) -> None:
        self.pack = PackedSwipeDataset(pack_dir, in_memory=True)
        self.base_coords, self.base_mask = layout_dict_to_array(DEFAULT_QWERTY_LAYOUT)
        self.dct_nx = dct_nx
        self.dct_ny = dct_ny
        self.co_aug = co_aug
        self.aug_cfg = CoAugConfig()
        self.seed = seed

    def __len__(self) -> int:
        return len(self.pack)

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        pts, dt, tgt = self.pack.get(idx)
        keys, mask = self.base_coords, self.base_mask
        if self.co_aug:
            rng = np.random.default_rng(self.seed + idx * 1000003 + int(time.time_ns() & 0xFFFF))
            pts, dt, tgt, keys, mask = apply_co_augmentation(
                pts, dt, tgt, keys, mask, rng=rng, cfg=self.aug_cfg, allow_time_reverse=True
            )
        feats = extract_features(pts, dt, max_frames=DEFAULT_MAX_FRAMES)
        basis = compute_dct_basis(keys, nx=self.dct_nx, ny=self.dct_ny)
        return {
            "feats": feats,
            "dct_basis": basis,
            "key_mask": mask,
            "romaji_ids": tgt,
            "kana_ids": np.zeros((0,), dtype=np.int64),
        }


class HybridJapaneseGlideDataset(Dataset):
    """Stage 2 dataset mixing:
      - On-the-fly Minimum-Jerk Japanese Romaji (with Sumire layout randomization & loop/dwell/through)
      - Optional pre-generated Neural Synthesizer A Japanese trajectories
      - Replay of real human FUTO Co-Aug trajectories (preserves real-finger motor physics!)
    """

    def __init__(
        self,
        chunks_tsv: Path,
        epoch_size: int = 500000,
        futo_pack_dir: Optional[Path] = None,
        neural_synth_pack_dir: Optional[Path] = None,
        futo_replay_prob: float = 0.25,
        neural_synth_prob: float = 0.35,
        dct_nx: int = 8,
        dct_ny: int = 6,
        seed: int = 123,
    ) -> None:
        self.epoch_size = epoch_size
        self.dct_nx = dct_nx
        self.dct_ny = dct_ny
        self.seed = seed
        self.mj_cfg = MinJerkConfig()
        self.aug_cfg = CoAugConfig(
            hflip_prob=0.15,
            vflip_prob=0.10,
            time_reverse_prob=0.0,  # Keep forward direction when training aux Kana CTC head
            max_rot_deg=8.0,
        )

        # Load weighted Hiragana chunks
        self.chunks: List[str] = []
        weights: List[float] = []
        with chunks_tsv.open("r", encoding="utf-8") as f:
            _ = f.readline()
            for line in f:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) >= 2:
                    self.chunks.append(parts[0])
                    weights.append(max(1e-4, float(parts[1])))
        w_arr = np.array(weights, dtype=np.float64)
        self.probs = w_arr / w_arr.sum()
        # Precomputed CDF for O(log N) sampling per item (10,000x faster than rng.choice(p=...))
        self.cdf = np.cumsum(self.probs)
        self.cdf[-1] = 1.0

        self.futo = PackedSwipeDataset(futo_pack_dir, in_memory=True) if futo_pack_dir else None
        self.nsynth = (
            PackedSwipeDataset(neural_synth_pack_dir, in_memory=True)
            if neural_synth_pack_dir
            else None
        )
        self.futo_replay_prob = futo_replay_prob if self.futo is not None else 0.0
        self.neural_synth_prob = neural_synth_prob if self.nsynth is not None else 0.0
        self.base_coords, self.base_mask = layout_dict_to_array(DEFAULT_QWERTY_LAYOUT)

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng(self.seed + idx * 1000033 + int(time.time_ns() & 0xFFFFF))
        u = rng.random()

        # 1. Real human FUTO Co-Aug replay (keeps real touchscreen kinematics razor sharp!)
        if self.futo is not None and u < self.futo_replay_prob:
            ridx = int(rng.integers(0, len(self.futo)))
            pts, dt, tgt = self.futo.get(ridx)
            pts, dt, tgt, keys, mask = apply_co_augmentation(
                pts, dt, tgt, self.base_coords, self.base_mask,
                rng=rng, cfg=CoAugConfig(), allow_time_reverse=True,
            )
            return {
                "feats": extract_features(pts, dt, max_frames=DEFAULT_MAX_FRAMES),
                "dct_basis": compute_dct_basis(keys, nx=self.dct_nx, ny=self.dct_ny),
                "key_mask": mask,
                "romaji_ids": tgt,
                "kana_ids": np.zeros((0,), dtype=np.int64),
            }

        # 2. Pre-generated Neural Synthesizer A Japanese trajectories
        if self.nsynth is not None and u < self.futo_replay_prob + self.neural_synth_prob:
            ridx = int(rng.integers(0, len(self.nsynth)))
            pts, dt, tgt = self.nsynth.get(ridx)
            pts, dt, tgt, keys, mask = apply_co_augmentation(
                pts, dt, tgt, self.base_coords, self.base_mask,
                rng=rng, cfg=self.aug_cfg, allow_time_reverse=False,
            )
            return {
                "feats": extract_features(pts, dt, max_frames=DEFAULT_MAX_FRAMES),
                "dct_basis": compute_dct_basis(keys, nx=self.dct_nx, ny=self.dct_ny),
                "key_mask": mask,
                "romaji_ids": tgt,
                "kana_ids": np.zeros((0,), dtype=np.int64),
            }

        # 3. On-the-fly Minimum-Jerk Japanese Romaji synthesis (with layout randomization & Multi-Task Kana)
        c_idx = int(np.searchsorted(self.cdf, rng.random()))
        c_idx = min(c_idx, len(self.chunks) - 1)
        hira = self.chunks[c_idx]
        keys, mask = randomize_sumire_layout(rng, include_hyphen_prob=0.65)
        exp_cfg = RomajiExpandConfig(hyphen_key_available=bool(mask[-1]))
        romaji = expand_hiragana_to_romaji(hira, rng=rng, cfg=exp_cfg)
        pts, dt, ctc_romaji, _ = synthesize_trajectory(romaji, keys, mask, rng=rng, cfg=self.mj_cfg)
        rom_ids = np.array(encode_romaji(ctc_romaji), dtype=np.int64)
        if len(rom_ids) == 0:
            rom_ids = np.array([1], dtype=np.int64)
        kana_ids = np.array(encode_hiragana(hira), dtype=np.int64)

        feats = extract_features(pts, dt, max_frames=DEFAULT_MAX_FRAMES)
        # Ensure CTC feasibility: input frames >= target length
        if len(feats) < len(rom_ids):
            rom_ids = rom_ids[: len(feats)]
        if len(feats) < len(kana_ids):
            kana_ids = np.zeros((0,), dtype=np.int64)

        return {
            "feats": feats,
            "dct_basis": compute_dct_basis(keys, nx=self.dct_nx, ny=self.dct_ny),
            "key_mask": mask,
            "romaji_ids": rom_ids,
            "kana_ids": kana_ids,
        }


def collate_glide_batch(samples: Sequence[Dict[str, np.ndarray]]) -> Dict[str, torch.Tensor]:
    bsz = len(samples)
    lengths = torch.tensor([len(s["feats"]) for s in samples], dtype=torch.long)
    max_t = int(lengths.max().item())
    feat_dim = samples[0]["feats"].shape[-1]

    feats = torch.zeros((bsz, max_t, feat_dim), dtype=torch.float32)
    for i, s in enumerate(samples):
        t = len(s["feats"])
        feats[i, :t] = torch.from_numpy(s["feats"])

    dct_basis = torch.from_numpy(np.stack([s["dct_basis"] for s in samples], axis=0))
    key_mask = torch.from_numpy(np.stack([s["key_mask"] for s in samples], axis=0))

    rom_lens = torch.tensor([len(s["romaji_ids"]) for s in samples], dtype=torch.long)
    rom_cat = torch.from_numpy(np.concatenate([s["romaji_ids"] for s in samples], axis=0))

    kana_lens = torch.tensor([len(s["kana_ids"]) for s in samples], dtype=torch.long)
    kana_nonempty = [s["kana_ids"] for s in samples if len(s["kana_ids"]) > 0]
    kana_cat = (
        torch.from_numpy(np.concatenate(kana_nonempty, axis=0))
        if kana_nonempty
        else torch.zeros((0,), dtype=torch.long)
    )

    return {
        "feats": feats,
        "lengths": lengths,
        "dct_basis": dct_basis,
        "key_mask": key_mask,
        "romaji_targets": rom_cat,
        "romaji_lengths": rom_lens,
        "kana_targets": kana_cat,
        "kana_lengths": kana_lens,
    }


def apply_fake_int8_qat_noise(model: SumireGlideTCN) -> None:
    """Lightweight weight noise injection for QAT fine-tuning (Stage 3)."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim >= 2 and "norm" not in name and not name.startswith("aux_kana_head."):
                flat = param.view(param.size(0), -1)
                scale = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
                shape = [param.size(0)] + [1] * (param.ndim - 1)
                s = scale.view(*shape)
                q = torch.clamp(torch.round(param / s), -127.0, 127.0) * s
                param.copy_(0.5 * param + 0.5 * q)


def train_one_epoch(
    model: SumireGlideTCN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    device: torch.device,
    use_amp: bool,
    aux_kana_weight: float = 0.25,
    qat_mode: bool = False,
) -> Dict[str, float]:
    model.train()
    ctc_fn = nn.CTCLoss(blank=0, zero_infinity=True)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda" and amp_dtype == torch.float16))

    tot_loss = 0.0
    tot_rom = 0.0
    tot_kana = 0.0
    steps = 0
    t_start = time.time()
    total_batches = len(loader)
    log_every = max(1, total_batches // 5)

    for batch in loader:
        feats = batch["feats"].to(device, non_blocking=True)
        lengths = batch["lengths"].to(device, non_blocking=True)
        basis = batch["dct_basis"].to(device, non_blocking=True)
        kmask = batch["key_mask"].to(device, non_blocking=True)
        rom_tgt = batch["romaji_targets"].to(device, non_blocking=True)
        rom_len = batch["romaji_lengths"].to(device, non_blocking=True)
        kana_len = batch["kana_lengths"]

        has_kana = aux_kana_weight > 0.0 and bool((kana_len > 0).any())
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
            out = model(feats, basis, key_mask=kmask, lengths=lengths, return_aux_kana=has_kana)
            # CTCLoss expects [T, B, V] log_probs in float32 for numerical stability
            rom_lp = F.log_softmax(out["romaji_logits"].float(), dim=-1).transpose(0, 1)
            loss_rom = ctc_fn(rom_lp, rom_tgt, lengths, rom_len)

            loss_kana = torch.tensor(0.0, device=device)
            if has_kana and "kana_logits" in out:
                valid_idx = (kana_len > 0).nonzero(as_tuple=False).squeeze(-1)
                kana_lp = F.log_softmax(out["kana_logits"][valid_idx].float(), dim=-1).transpose(0, 1)
                kana_tgt = batch["kana_targets"].to(device, non_blocking=True)
                loss_kana = ctc_fn(kana_lp, kana_tgt, lengths[valid_idx], kana_len[valid_idx].to(device))

            loss = loss_rom + aux_kana_weight * loss_kana

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        if qat_mode:
            apply_fake_int8_qat_noise(model)

        if scheduler is not None:
            scheduler.step()

        tot_loss += float(loss.item())
        tot_rom += float(loss_rom.item())
        tot_kana += float(loss_kana.item())
        steps += 1
        if steps % log_every == 0 or steps == total_batches:
            elapsed = max(1e-3, time.time() - t_start)
            sps = (steps * feats.size(0)) / elapsed
            print(
                f"  step {steps}/{total_batches} | loss={tot_loss/steps:.4f} "
                f"({sps:.0f} samples/s)",
                flush=True,
            )

    denom = max(steps, 1)
    return {"loss": tot_loss / denom, "romaji_ctc": tot_rom / denom, "kana_ctc": tot_kana / denom}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Sumire Lite 1D-TCN + 2D-DCT Glide Encoder.")
    parser.add_argument("--stage", type=int, choices=[1, 2, 3], required=True)
    parser.add_argument("--futo-train-dir", type=Path, default=None)
    parser.add_argument("--ja-chunks-tsv", type=Path, default=None)
    parser.add_argument("--neural-synth-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--export-sgm", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--epoch-size", type=int, default=400000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--aux-kana-weight", type=float, default=0.25)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = select_device(args.device)
    cfg = TCNConfig(use_aux_kana_head=(args.stage >= 2))
    model = SumireGlideTCN(cfg).to(device)
    print(f"Device: {device} | Inference params: {model.count_inference_parameters():,}")

    start_epoch = 0
    if args.resume is not None and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device)
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        print(f"Loaded checkpoint {args.resume} (missing={missing}, unexpected={unexpected})")
        if ckpt.get("stage") == args.stage:
            start_epoch = int(ckpt.get("epoch", 0))

    if args.stage == 1:
        assert args.futo_train_dir is not None, "--futo-train-dir required for Stage 1"
        ds: Dataset = FutoCoAugDataset(args.futo_train_dir, co_aug=True)
        aux_w = 0.0
    else:
        assert args.ja_chunks_tsv is not None, "--ja-chunks-tsv required for Stage 2/3"
        ds = HybridJapaneseGlideDataset(
            chunks_tsv=args.ja_chunks_tsv,
            epoch_size=args.epoch_size,
            futo_pack_dir=args.futo_train_dir,
            neural_synth_pack_dir=args.neural_synth_dir,
        )
        aux_w = args.aux_kana_weight

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=(args.stage == 1),
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_glide_batch,
        drop_last=True,
    )

    lr = args.lr if args.stage < 3 else args.lr * 0.1
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    total_steps = max(1, (args.epochs - start_epoch) * len(loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.02)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for ep in range(start_epoch, args.epochs):
        t0 = time.time()
        metrics = train_one_epoch(
            model,
            loader,
            optimizer,
            scheduler,
            device=device,
            use_amp=(device.type == "cuda"),
            aux_kana_weight=aux_w,
            qat_mode=(args.stage == 3),
        )
        dt = time.time() - t0
        print(
            f"[Stage {args.stage} | Ep {ep+1}/{args.epochs}] "
            f"loss={metrics['loss']:.4f} rom={metrics['romaji_ctc']:.4f} "
            f"kana={metrics['kana_ctc']:.4f} ({dt:.1f}s)"
        )
        ckpt_path = args.checkpoint_dir / f"stage{args.stage}_latest.pt"
        torch.save({"stage": args.stage, "epoch": ep + 1, "model": model.state_dict(), "cfg": cfg.__dict__}, ckpt_path)

    if args.export_sgm is not None:
        info = export_sgm(model, args.export_sgm)
        print(f"Exported INT8 SGM -> {args.export_sgm}: {json.dumps(info)}")


if __name__ == "__main__":
    main()
