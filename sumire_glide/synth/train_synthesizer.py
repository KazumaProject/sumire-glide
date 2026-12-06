"""CLI trainer & generator for AI Trajectory Synthesizers A (Train 80%) and B (Holdout 20%).

Usage on Colab L4/A100:
  # Train Generator A on futo_train80 (~15-20 min) & generate Japanese training pack:
  python -m sumire_glide.synth.train_synthesizer \
      --arch gen_a --futo-pack data/packed/futo_train80 \
      --save-ckpt checkpoints/gen_a.pt \
      --generate-ja-tsv data/ja/ja_chunks.tsv \
      --generate-out data/packed/ja_neural_synth_a \
      --generate-count 1000000

  # Train independent Generator B on futo_holdout20 (~15-20 min) for Track 2 eval:
  python -m sumire_glide.synth.train_synthesizer \
      --arch gen_b --futo-pack data/packed/futo_holdout20 \
      --save-ckpt checkpoints/gen_b.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from sumire_glide.data_prep.pack_futo import PackedSwipeDataset, PackedSwipeWriter
from sumire_glide.data_prep.romaji_expander import expand_hiragana_to_romaji
from sumire_glide.model.features import resample_trajectory
from sumire_glide.model.train import select_device
from sumire_glide.synth.layout_aug import (
    DEFAULT_QWERTY_LAYOUT,
    decode_romaji,
    layout_dict_to_array,
)
from sumire_glide.synth.neural_synth import (
    BiGRUMDNSynthesizer,
    TransformerCVAESynthesizer,
    build_key_guide_path,
    cvae_loss,
)


class RealGuidePairDataset(Dataset):
    """Pairs each real FUTO swipe with its linearly interpolated key-center guide path."""

    def __init__(self, pack_dir: Path, max_frames: int = 96) -> None:
        self.pack = PackedSwipeDataset(pack_dir, in_memory=True)
        self.key_coords, _ = layout_dict_to_array(DEFAULT_QWERTY_LAYOUT)
        self.max_frames = max_frames

    def __len__(self) -> int:
        return len(self.pack)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts, dt, tgt = self.pack.get(idx)
        xy, dt_r = resample_trajectory(pts, dt, resample_dt_ms=14.0, max_frames=self.max_frames)
        word = decode_romaji(tgt.tolist())
        guide = build_key_guide_path(word, self.key_coords, n_frames=len(xy))
        log_dt = np.log(np.clip(dt_r, 4.0, 90.0)).astype(np.float32)
        return guide, xy.astype(np.float32), log_dt


def _collate_pairs(batch: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]):
    bsz = len(batch)
    lens = [len(x[0]) for x in batch]
    max_t = max(lens)
    guide = torch.zeros((bsz, max_t, 3), dtype=torch.float32)
    xy = torch.zeros((bsz, max_t, 2), dtype=torch.float32)
    ldt = torch.zeros((bsz, max_t), dtype=torch.float32)
    valid = torch.zeros((bsz, max_t), dtype=torch.bool)
    for i, (g, p, d) in enumerate(batch):
        t = len(g)
        guide[i, :t] = torch.from_numpy(g)
        xy[i, :t] = torch.from_numpy(p)
        ldt[i, :t] = torch.from_numpy(d)
        valid[i, :t] = True
    return guide, xy, ldt, valid


@torch.no_grad()
def generate_japanese_pack(
    model: torch.nn.Module,
    chunks_tsv: Path,
    out_dir: Path,
    count: int,
    device: torch.device,
    batch_size: int = 512,
    seed: int = 2026,
) -> dict:
    """Batch-synthesize realistic human-like Japanese Romaji swipes on GPU and pack to mmap."""
    model.eval()
    rng = np.random.default_rng(seed)
    key_coords, _ = layout_dict_to_array(DEFAULT_QWERTY_LAYOUT)

    chunks: List[str] = []
    weights: List[float] = []
    with chunks_tsv.open("r", encoding="utf-8") as f:
        _ = f.readline()
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 2:
                chunks.append(parts[0])
                weights.append(max(1e-4, float(parts[1])))
    probs = np.array(weights, dtype=np.float64)
    probs /= probs.sum()

    writer = PackedSwipeWriter()
    done = 0
    while done < count:
        b = min(batch_size, count - done)
        idxs = rng.choice(len(chunks), size=b, p=probs)
        romajis = [expand_hiragana_to_romaji(chunks[int(i)], rng=rng) for i in idxs]
        # Match realistic duration ~5-8 frames per character
        frame_lens = [max(8, min(96, int(len(r) * rng.uniform(5.0, 8.5)))) for r in romajis]
        max_t = max(frame_lens)
        guides = np.zeros((b, max_t, 3), dtype=np.float32)
        for i, (rom, fl) in enumerate(zip(romajis, frame_lens)):
            guides[i, :fl] = build_key_guide_path(rom, key_coords, n_frames=fl)

        g_t = torch.from_numpy(guides).to(device)
        s_xy, s_dt = model.sample(g_t)
        s_xy_np = s_xy.cpu().numpy()
        s_dt_np = s_dt.cpu().numpy()

        for i, (rom, fl) in enumerate(zip(romajis, frame_lens)):
            coords = np.concatenate([s_xy_np[i, :fl], s_dt_np[i, :fl, None]], axis=-1).astype(np.float16)
            writer.add(coords, rom)
        done += b

    return writer.save(out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AI Trajectory Synthesizer A (CVAE) or B (BiGRU-MDN).")
    parser.add_argument("--arch", choices=["gen_a", "gen_b"], required=True)
    parser.add_argument("--futo-pack", type=Path, required=True)
    parser.add_argument("--save-ckpt", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--generate-ja-tsv", type=Path, default=None)
    parser.add_argument("--generate-out", type=Path, default=None)
    parser.add_argument("--generate-count", type=int, default=500000)
    args = parser.parse_args()

    device = select_device(args.device)
    ds = RealGuidePairDataset(args.futo_pack)
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=(device.type == "cuda"), collate_fn=_collate_pairs, drop_last=True,
    )

    if args.arch == "gen_a":
        model: torch.nn.Module = TransformerCVAESynthesizer().to(device)
    else:
        model = BiGRUMDNSynthesizer().to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        tot, steps = 0.0, 0
        for guide, xy, ldt, valid in loader:
            guide, xy, ldt, valid = guide.to(device), xy.to(device), ldt.to(device), valid.to(device)
            opt.zero_grad(set_to_none=True)
            if args.arch == "gen_a":
                pxy, pldt, mu, logvar = model(guide, xy, ldt, pad_mask=~valid)
                loss = cvae_loss(pxy, pldt, xy, ldt, mu, logvar, valid_mask=valid)
            else:
                loss = model.mdn_loss(guide, xy, ldt, valid_mask=valid)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot += float(loss.item())
            steps += 1
        print(f"[{args.arch} | Ep {ep+1}/{args.epochs}] loss={tot/max(1,steps):.4f} ({time.time()-t0:.1f}s)")

    args.save_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": args.arch, "model": model.state_dict()}, args.save_ckpt)

    if args.generate_ja_tsv is not None and args.generate_out is not None:
        stats = generate_japanese_pack(
            model, args.generate_ja_tsv, args.generate_out, count=args.generate_count, device=device
        )
        print("Generated Japanese pack:", json.dumps(stats))


if __name__ == "__main__":
    main()
