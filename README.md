# sumire-glide

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hugging Face Model](https://img.shields.io/badge/HF%20Model-KazumaNaka%2Fsumire--glide--v1-yellow)](https://huggingface.co/KazumaNaka/sumire-glide-v1)
[![Hugging Face Dataset](https://img.shields.io/badge/HF%20Dataset-KazumaNaka%2Fsumire--glide--ja--synth-orange)](https://huggingface.co/datasets/KazumaNaka/sumire-glide-ja-synth)

**Zero-external-ML-dependency, 100% offline C++17 / ARM NEON neural QWERTY glide (swipe) typing engine** for **Japanese Romaji** and **English**, built for [Sumire (JapaneseKeyboard)](https://github.com/KazumaProject/JapaneseKeyboard) Lite / F-Droid builds.

- **445 KB INT8 neural encoder** (`sumire_glide_v1.sgm`, 416,052 inference parameters) — **zero** ONNX Runtime / LiteRT / TensorFlow Lite / PyTorch Mobile dependencies.
- **Layout-agnostic 2D-DCT spectral spatial head** — adapts in <0.05 ms to any screen size, one-handed layout, 9-key English QWERTY, or Sumire's 10-key Japanese Romaji middle row (`a..k, l, ー`).
- **Dual-language C++17 decoding**:
  - **Japanese Romaji**: Frame-synchronous Romaji Automaton + 4-gram Hiragana LM + 100K Reading Mini-Trie (`sumire_kana_v1.slm`, 1.10 MB compressed), supporting Hepburn/Kunrei variants, straight-through sokuon (`っ`) / hatsuon (`ん`) rescue, choonpu (`ー`), and Renbunsetsu multi-segment KKC integration.
  - **English & Romaji-mode hybrid English**: 190,545-word compact C++ QGIX Trie CTC beam search (loads Sumire's existing English index in 39 ms with zero extra model bytes), including iOS 18-style dual-hit candidate injection for Romaji-overlapping words (`make`, `take`, `home`, `code`, `note`).
- **Zero-English-Bias spatial training**: Trained with geometric co-augmentation (flips, rotations, shear, scale, time-reversal) on [`futo-org/swipe.futo.org`](https://huggingface.co/datasets/futo-org/swipe.futo.org) (MIT) + Transformer-CVAE & Minimum-Jerk synthetic Japanese trajectories.

---

## Architecture

```mermaid
flowchart LR
    T["Touch Trajectory (x, y, dt)"] --> F["12-ch Kinematic Features (features.cpp)"]
    F --> TCN["8-Layer Dilated Depthwise-Separable 1D-TCN + GLU (INT8 / ARM NEON)"]
    L["Live Key Centers [0,1]^2"] --> DCT["2D-DCT Spectral Basis (8x6 = 48 modes)"]
    TCN --> HEAD["Layout-Agnostic Spatial Logits (28 classes: blank, a-z, '-')"]
    DCT --> HEAD
    HEAD --> JA["Japanese Romaji Automaton + 4-gram SLM Beam Search (5.7 ms)"]
    HEAD --> EN["190K-Word QGIX Trie CTC Beam Search (2.5 ms)"]
    JA --> IME["Sumire IME / KKC Renbunsetsu & Hybrid Candidate Bar"]
    EN --> IME
```

---

## Benchmarks (Verified C++17 / ARM NEON Runtime)

### 1. Zero-English-Bias Verification (Real Human Holdout 20%, Raw Greedy CTC, No LM)

| Track | Dataset (Real Human Swipes) | Samples | Raw CTC CER |
| :--- | :--- | :---: | :---: |
| **1a** | Real Human English Holdout | 1,500 | **18.73%** |
| **1b** | Time-Reversed Holdout (Unknown-Language Control) | 1,500 | **18.51%** |
| **1c** | Real Wikipedia Japanese Loanwords (`tokyo`, `anime`, `ramen`, ...) | 143 | **18.21%** |

> Because the time-reversed CER (`18.51%`) matches normal English CER (`18.73%`), the encoder relies on pure spatial trajectory geometry rather than memorized English spelling priors.

### 2. Japanese Romaji Diagnostic Slices (C++17 NEON, `sumire_glide_v1.sgm` + `sumire_kana_v1.slm`)

| Slice | Samples | Top-1 | Top-3 |
| :--- | :---: | :---: | :---: |
| `hatsuon` (`にほん`, `かんたん`, `ぜんぜん`, ...) | 24 | **100.0%** | **100.0%** |
| `short_particle` (`は`, `が`, `です`, `ます`, ...) | 33 | **97.0%** | **100.0%** |
| `general_bunsetsu` (`ありがとう`, `きょうは`, `とうきょう`, ...) | 45 | **93.3%** | **93.3%** |
| `hepburn_kunrei_pairs` (`しごと`/`sigoto`, `つかう`/`tukau`, ...) | 24 | **91.7%** | **91.7%** |
| `uio_cluster` (`きょう`, `こう`, `きゅう`, `こい`, ...) | 30 | **83.3%** | **90.0%** |
| `sokuon` (`きって`, `まって`, `ちょっと`, straight-through incl.) | 24 | **79.2%** | **100.0%** |
| **Overall (180 swipes, avg latency 5.70 ms/swipe)** | **180** | **90.00%** | **96.11%** |

### 3. English Neural CTC & Sumire 10-Key Romaji Hybrid Layout

| Benchmark | Result | Latency |
| :--- | :---: | :---: |
| English QWERTY CTC Beam Search (190,545-word Trie, 34 in-vocab words incl. straight-through doubles) | **94.1% Top-1 / 100.0% Top-3** | **2.49 ms / swipe** |
| Sumire 10-Key Romaji Middle Row (`a..k, l, ー`) — English words containing `'l'` | **10/10 (100%)** | — |
| Sumire 10-Key Romaji Middle Row — Choonpu (`ー`) words (`らーめん`, `こーひー`, ...) | **10/10 emit `ー` (7/10 Top-1, 9/10 Top-2)** | — |
| Romaji-Overlapping Hybrid Words (`make`, `take`, `home`, `code`, `note`, ...) | **10/10 keep Japanese #1 + inject English Top-3/4** | — |
| PyTorch INT8 ↔ C++17 NEON Numerical Parity | **`max_abs_diff = 0.000006`** | — |

### 4. APK Footprint (Sumire Lite / F-Droid)

| Asset | Uncompressed | Compressed (APK) |
| :--- | :---: | :---: |
| `sumire_glide_v1.sgm` (Per-channel INT8 1D-TCN + 2D-DCT) | 456 KB | 431 KB |
| `sumire_kana_v1.slm` (120K 4-gram LM + 100K Reading Mini-Trie) | 2.85 MB | 1.10 MB |
| `libsumire_glide.so` (C++17 / ARM NEON JNI runtime) | ~110 KB / ABI | ~55 KB |
| **Total APK Asset Delta** | **3.30 MB** | **~1.54 MB** |

---

## Pretrained Weights & Synthetic Dataset (Hugging Face)

| Repository | License | Contents |
| :--- | :---: | :--- |
| **[KazumaNaka/sumire-glide-v1](https://huggingface.co/KazumaNaka/sumire-glide-v1)** | **Apache-2.0** | `sumire_glide_v1.sgm` (445 KB INT8), `model_fp32.safetensors`, `model_stage2_fp32.safetensors`, `cvae_synthesizer.safetensors`, `config.json`, `eval_report.json` |
| **[KazumaNaka/sumire-glide-ja-synth](https://huggingface.co/datasets/KazumaNaka/sumire-glide-ja-synth)** | **CC BY-SA 4.0** | Synthetic Japanese Romaji swipe trajectories (Apache Parquet, `standard_qwerty` + `sumire_romaji_10col`) + `lm/sumire_kana_v1.slm` |

### Related Sumire IME Integration PRs
- [KazumaProject/JapaneseKeyboard#1454](https://github.com/KazumaProject/JapaneseKeyboard/pull/1454) — Unified QWERTY glide trail overlay, fade/width settings, and gesture conflict fixes
- [KazumaProject/JapaneseKeyboard#1455](https://github.com/KazumaProject/JapaneseKeyboard/pull/1455) — C++17/NEON neural QWERTY glide engine integration for Japanese Romaji & English

---

## Quickstart

### 1. Python Pipeline & Tests

```bash
git clone --recursive https://github.com/KazumaProject/sumire-glide.git
cd sumire-glide
pip install -e ".[data,dev]"
pytest tests/test_pipeline.py
```

### 2. Build & Verify C++17 Native Runtime

```bash
cmake -S cpp_runtime -B cpp_runtime/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp_runtime/build -j
```

With `sumire_glide_v1.sgm` and `sumire_kana_v1.slm` downloaded from Hugging Face into `artifacts/`:

```bash
./cpp_runtime/build/eval_cpp_model artifacts/sumire_glide_v1.sgm artifacts/sumire_kana_v1.slm <swipes.tsv>
```

### 3. Reproducible Training on Google Colab (L4 / A100)

Open [`notebooks/colab_l4_a100_pipeline.ipynb`](notebooks/colab_l4_a100_pipeline.ipynb) on Google Colab with an **L4** or **A100** GPU (~15–35 minutes end-to-end):
1. Downloads [`futo-org/swipe.futo.org`](https://huggingface.co/datasets/futo-org/swipe.futo.org) (MIT) with strict 80/20 session split.
2. Extracts Japanese vocabulary read-only from `third_party/kotlin-kana-kanji-converter` and builds `sumire_kana_v1.slm`.
3. Trains Transformer-CVAE trajectory synthesizer (`gen_a`) and independent holdout evaluator (`gen_b`).
4. Runs 3-stage training: Stage 1 (real-human co-aug pretraining) → Stage 2 (4-way hybrid Japanese + real replay + aux Kana CTC) → Stage 3 (QAT + INT8 `.sgm` export).

---

## Repository Structure

```text
sumire-glide/
├── cpp_runtime/            # Zero-dependency C++17/ARM NEON inference + Ja/En decoders + JNI
│   ├── include/sumire_glide.hpp
│   ├── src/{features,sgm_tcn,slm_decoder,english_decoder,jni_bridge,c_api}.cpp
│   └── tests/{test_cpp_parity,eval_cpp_model}.cpp
├── sumire_glide/           # PyTorch training, data prep, synthesizers, SGM/SLM exporters
│   ├── data_prep/          # pack_futo, extract_ja_chunks, romaji_expander, build_kana_lm
│   ├── synth/              # layout_aug (2D-DCT), min_jerk, neural_synth (CVAE / BiGRU-MDN)
│   ├── model/              # features, tcn_encoder, dct_head, train, export_sgm
│   └── decode/             # romaji_automaton, sync_beam_search, evaluate
├── scripts/                # Hugging Face release exporter (safetensors + Parquet)
├── android_bridge/         # Reference Kotlin/Android integration guide & bridge
├── notebooks/              # End-to-end Colab L4/A100 training notebook
└── tests/                  # Pytest pipeline unit tests
```

---

## License & Attribution

- **Source code & trained neural weights**: [Apache License 2.0](LICENSE)
- **Third-party datasets & dictionaries**: See [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md). Raw trajectories from `futo-org/swipe.futo.org` (MIT) are not redistributed in this repository; download them directly from Hugging Face via `sumire_glide.data_prep.pack_futo`.
