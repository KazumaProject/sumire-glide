"""Per-channel INT8 quantization & flat binary export (.sgm: Sumire Glide Model).

Binary format v1 (little-endian, designed for zero-copy mmap in C++20/NEON):
  Header (40 bytes):
    magic:        4s  = b"SGM1"
    version:      u32 = 1
    input_dim:    u32 = 12
    hidden_dim:   u32 = 128
    num_layers:   u32 = 8
    kernel_size:  u32 = 5
    dct_nx:       u32 = 8
    dct_ny:       u32 = 6
    num_tensors:  u32
    reserved:     u32 = 0
  Dilations table: num_layers * u32
  Tensor directory (per tensor):
    name_len:     u16
    name:         UTF-8 bytes
    dtype:        u8 (0 = FP32, 1 = INT8 per-channel symmetric)
    ndim:         u8
    shape:        ndim * u32
    If dtype == 0 (FP32): raw float32 data
    If dtype == 1 (INT8):
      scale_len:  u32 (= shape[0], per-out-channel scales)
      scales:     scale_len * float32
      weights:    prod(shape) * int8

Includes a pure-NumPy reference loader & forward pass so we can verify INT8 quantization
fidelity AND generate golden test vectors for the Sumire Lite C++20/NEON kernel!
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from sumire_glide.model.tcn_encoder import SumireGlideTCN, TCNConfig

SGM_MAGIC = b"SGM1"
SGM_VERSION = 1
DTYPE_FP32 = 0
DTYPE_INT8_PER_CH = 1


def quantize_per_channel_int8(weight: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-out-channel (axis=0) INT8 quantization."""
    w = weight.astype(np.float32)
    flat = w.reshape(w.shape[0], -1)
    max_abs = np.max(np.abs(flat), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    broadcast_shape = (w.shape[0],) + (1,) * (w.ndim - 1)
    q = np.clip(np.round(w / scales.reshape(broadcast_shape)), -127, 127).astype(np.int8)
    return q, scales


def dequantize_per_channel_int8(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    broadcast_shape = (q.shape[0],) + (1,) * (q.ndim - 1)
    return q.astype(np.float32) * scales.reshape(broadcast_shape)


def _should_quantize(name: str, arr: np.ndarray) -> bool:
    """Quantize Conv1d & Linear weight matrices (ndim >= 2); keep biases/LayerNorm/scalars FP32."""
    if arr.ndim < 2:
        return False
    if "norm" in name:
        return False
    return name.endswith(".weight")


def export_sgm(model: SumireGlideTCN, output_path: str | Path) -> Dict[str, int]:
    """Export trained SumireGlideTCN (excluding aux_kana_head) to compact INT8 .sgm binary."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = model.cfg

    # Collect inference-only state_dict entries in deterministic order
    tensors: List[Tuple[str, np.ndarray]] = []
    for name, param in model.state_dict().items():
        if name.startswith("aux_kana_head."):
            continue
        tensors.append((name, param.detach().cpu().float().numpy()))

    with out_path.open("wb") as f:
        header = struct.pack(
            "<4s9I",
            SGM_MAGIC,
            SGM_VERSION,
            cfg.input_dim,
            cfg.hidden_dim,
            len(cfg.dilations),
            cfg.kernel_size,
            cfg.dct_nx,
            cfg.dct_ny,
            len(tensors),
            0,
        )
        f.write(header)
        f.write(struct.pack(f"<{len(cfg.dilations)}I", *cfg.dilations))

        quantized_params = 0
        fp32_params = 0
        for name, arr in tensors:
            name_bytes = name.encode("utf-8")
            is_q = _should_quantize(name, arr)
            dtype = DTYPE_INT8_PER_CH if is_q else DTYPE_FP32
            f.write(struct.pack("<HBB", len(name_bytes), dtype, arr.ndim))
            f.write(name_bytes)
            f.write(struct.pack(f"<{arr.ndim}I", *arr.shape))
            if is_q:
                q, scales = quantize_per_channel_int8(arr)
                f.write(struct.pack("<I", len(scales)))
                f.write(scales.tobytes())
                f.write(q.tobytes())
                quantized_params += arr.size
            else:
                f.write(arr.astype(np.float32).tobytes())
                fp32_params += arr.size

    return {
        "file_bytes": out_path.stat().st_size,
        "quantized_params": quantized_params,
        "fp32_params": fp32_params,
        "num_tensors": len(tensors),
    }


def load_sgm(path: str | Path) -> Tuple[TCNConfig, Dict[str, np.ndarray]]:
    """Load and dequantize an .sgm file into (TCNConfig, dict of float32 numpy arrays)."""
    p = Path(path)
    with p.open("rb") as f:
        magic, version, in_dim, hid_dim, n_layers, k_size, nx, ny, n_tensors, _ = struct.unpack(
            "<4s9I", f.read(40)
        )
        if magic != SGM_MAGIC:
            raise ValueError(f"Invalid SGM magic: {magic!r}")
        if version != SGM_VERSION:
            raise ValueError(f"Unsupported SGM version: {version}")

        dilations = struct.unpack(f"<{n_layers}I", f.read(4 * n_layers))
        weights: Dict[str, np.ndarray] = {}
        for _ in range(n_tensors):
            name_len, dtype, ndim = struct.unpack("<HBB", f.read(4))
            name = f.read(name_len).decode("utf-8")
            shape = struct.unpack(f"<{ndim}I", f.read(4 * ndim))
            numel = int(np.prod(shape)) if shape else 1
            if dtype == DTYPE_INT8_PER_CH:
                (scale_len,) = struct.unpack("<I", f.read(4))
                scales = np.frombuffer(f.read(4 * scale_len), dtype=np.float32).copy()
                q = np.frombuffer(f.read(numel), dtype=np.int8).reshape(shape).copy()
                weights[name] = dequantize_per_channel_int8(q, scales)
            elif dtype == DTYPE_FP32:
                arr = np.frombuffer(f.read(4 * numel), dtype=np.float32).reshape(shape).copy()
                weights[name] = arr
            else:
                raise ValueError(f"Unknown dtype {dtype} for tensor {name}")

    cfg = TCNConfig(
        input_dim=in_dim,
        hidden_dim=hid_dim,
        kernel_size=k_size,
        dilations=tuple(dilations),
        dct_nx=nx,
        dct_ny=ny,
        use_aux_kana_head=False,
    )
    return cfg, weights


def load_sgm_into_torch(path: str | Path) -> SumireGlideTCN:
    """Load an .sgm INT8 model back into a PyTorch SumireGlideTCN for quantized evaluation."""
    cfg, weights = load_sgm(path)
    model = SumireGlideTCN(cfg)
    state = {k: torch.from_numpy(v) for k, v in weights.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    return model
