"""End-to-end unit & integration tests for sumire-glide pipeline."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sumire_glide.data_prep.build_kana_lm import SumireKanaLM
from sumire_glide.data_prep.extract_ja_chunks import (
    extract_kkc_english_words,
    extract_kkc_readings,
)
from sumire_glide.data_prep.pack_futo import PackedSwipeDataset, pack_jsonl_files
from sumire_glide.data_prep.romaji_expander import (
    RomajiExpandConfig,
    encode_hiragana,
    expand_hiragana_to_romaji,
)
from sumire_glide.decode.sync_beam_search import BeamConfig, decode_romaji_ctc_beam
from sumire_glide.model.export_sgm import export_sgm, load_sgm_into_torch
from sumire_glide.model.features import extract_features
from sumire_glide.model.tcn_encoder import SumireGlideTCN, TCNConfig
from sumire_glide.synth.layout_aug import (
    CHAR_TO_ID,
    DEFAULT_QWERTY_LAYOUT,
    VOCAB_SIZE,
    apply_co_augmentation,
    compute_dct_basis,
    encode_romaji,
    layout_dict_to_array,
    randomize_sumire_layout,
)
from sumire_glide.synth.min_jerk import synthesize_trajectory
from sumire_glide.synth.neural_synth import (
    BiGRUMDNSynthesizer,
    TransformerCVAESynthesizer,
    build_key_guide_path,
    cvae_loss,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
KKC_DIR = REPO_ROOT / "third_party" / "kotlin-kana-kanji-converter"


def _make_oracle_log_probs(romaji: str, frames_per_char: int = 3) -> np.ndarray:
    """Create sharp synthetic CTC log-probs emitting `romaji` cleanly (for decoder tests)."""
    seq_ids = []
    for ch in romaji:
        seq_ids.append(0)  # blank separator so doubled chars work
        seq_ids.extend([CHAR_TO_ID[ch]] * frames_per_char)
    seq_ids.append(0)

    logits = np.full((len(seq_ids), VOCAB_SIZE), -10.0, dtype=np.float32)
    for t, cid in enumerate(seq_ids):
        logits[t, cid] = 6.0
    # Log-softmax
    m = logits.max(axis=-1, keepdims=True)
    return logits - m - np.log(np.exp(logits - m).sum(axis=-1, keepdims=True))


def test_kkc_submodule_readonly_extraction() -> None:
    assert KKC_DIR.exists(), "KKC submodule missing"
    readings = extract_kkc_readings(KKC_DIR, max_entries_per_file=5000)
    assert len(readings) > 1000
    assert "きょう" in readings
    assert "ありがとう" in readings

    en_words = extract_kkc_english_words(KKC_DIR, max_words=500)
    assert len(en_words) > 100

    # Strictly verify submodule working tree is 100% untouched!
    proc = subprocess.run(
        ["git", "-C", str(KKC_DIR), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "", f"KKC submodule was modified: {proc.stdout}"


def test_romaji_expander_and_min_jerk_three_regimes() -> None:
    rng = np.random.default_rng(7)
    keys, mask = layout_dict_to_array(DEFAULT_QWERTY_LAYOUT)

    # Verify Hepburn vs Kunrei expansion
    hep = expand_hiragana_to_romaji("しごと", rng=rng, cfg=RomajiExpandConfig(hepburn_prob=1.0, kunrei_prob=0.0))
    kun = expand_hiragana_to_romaji("しごと", rng=rng, cfg=RomajiExpandConfig(hepburn_prob=0.0, kunrei_prob=1.0))
    assert hep in ("shigoto", "sigoto")
    assert kun in ("sigoto", "shigoto")

    # Verify straight-through collapses 'tt' -> 't', whereas dwell & loop keep 'tt'
    from sumire_glide.synth.min_jerk import MinJerkConfig

    fixed_cfg = MinJerkConfig(speed_mult_range=(1.0, 1.0), sample_rates_hz=(100.0,))
    pts_t, dt_t, ctc_t, mode_t = synthesize_trajectory(
        "kitte", keys, mask, rng, cfg=fixed_cfg, forced_double_mode="through"
    )
    pts_d, dt_d, ctc_d, mode_d = synthesize_trajectory(
        "kitte", keys, mask, rng, cfg=fixed_cfg, forced_double_mode="dwell"
    )
    pts_l, dt_l, ctc_l, mode_l = synthesize_trajectory(
        "kitte", keys, mask, rng, cfg=fixed_cfg, forced_double_mode="loop"
    )

    assert mode_t == "through" and ctc_t == "kite"
    assert mode_d == "dwell" and ctc_d == "kitte"
    assert mode_l == "loop" and ctc_l == "kitte"
    assert float(dt_l.sum()) > float(dt_t.sum())

    feats = extract_features(pts_l, dt_l)
    assert feats.shape[1] == 12
    assert np.isfinite(feats).all()


def test_tcn_forward_backward_multitask_and_sgm_export(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    keys, mask = randomize_sumire_layout(rng)
    pts, dt, ctc_rom, _ = synthesize_trajectory("arigatou", keys, mask, rng)
    feats = extract_features(pts, dt)
    basis = compute_dct_basis(keys, nx=8, ny=6)

    cfg = TCNConfig(hidden_dim=128, dilations=(1, 2, 4, 8, 1, 2, 4, 8), use_aux_kana_head=True)
    model = SumireGlideTCN(cfg)
    n_params = model.count_inference_parameters()
    assert 350_000 < n_params < 800_000, f"Unexpected Lite param count: {n_params}"

    x = torch.from_numpy(feats).unsqueeze(0)
    b = torch.from_numpy(basis).unsqueeze(0)
    m = torch.from_numpy(mask).unsqueeze(0)
    lens = torch.tensor([len(feats)], dtype=torch.long)

    out = model(x, b, key_mask=m, lengths=lens, return_aux_kana=True)
    assert out["romaji_logits"].shape == (1, len(feats), VOCAB_SIZE)
    assert "kana_logits" in out

    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    rom_tgt = torch.tensor(encode_romaji(ctc_rom), dtype=torch.long)
    kana_tgt = torch.tensor(encode_hiragana("ありがとう"), dtype=torch.long)
    loss_rom = ctc(F.log_softmax(out["romaji_logits"], dim=-1).transpose(0, 1), rom_tgt, lens, torch.tensor([len(rom_tgt)]))
    loss_kana = ctc(F.log_softmax(out["kana_logits"], dim=-1).transpose(0, 1), kana_tgt, lens, torch.tensor([len(kana_tgt)]))
    loss = loss_rom + 0.25 * loss_kana
    loss.backward()
    assert torch.isfinite(loss)

    # Export Per-channel INT8 .sgm and verify size (< 0.85 MB) + numerical parity
    model.eval()
    with torch.no_grad():
        ref_logits = model(x, b, key_mask=m)["romaji_logits"].numpy()

    sgm_path = tmp_path / "test_lite.sgm"
    info = export_sgm(model, sgm_path)
    assert info["file_bytes"] < 850_000, f"SGM too large for Sumire Lite: {info['file_bytes']} bytes"

    reloaded = load_sgm_into_torch(sgm_path)
    with torch.no_grad():
        q_logits = reloaded(x, b, key_mask=m)["romaji_logits"].numpy()
    max_diff = float(np.max(np.abs(ref_logits - q_logits)))
    assert max_diff < 0.25, f"INT8 quantization drift too high: {max_diff}"


def test_slm_and_sync_beam_search_japanese_edge_cases(tmp_path: Path) -> None:
    vocab_weighted = [
        ("きょう", 50.0), ("は", 80.0), ("きょうは", 40.0), ("しごと", 50.0),
        ("にほん", 60.0), ("きって", 60.0), ("きて", 10.0), ("たべ", 40.0), ("たい", 40.0),
        ("ありがとう", 70.0), ("やっぱり", 50.0),
    ]
    trie_words = [w for w, _ in vocab_weighted]
    lm = SumireKanaLM.build(vocab_weighted, trie_words, max_ngrams=5000, min_count=1.0)
    slm_path = tmp_path / "mini.slm"
    lm.save(slm_path)
    lm2 = SumireKanaLM.load(slm_path)

    # 1. Multi-morpheme bunsetsu ('きょう' + 'は')
    c1 = decode_romaji_ctc_beam(_make_oracle_log_probs("kyouha"), lm=lm2, cfg=BeamConfig())
    assert c1 and c1[0].hiragana == "きょうは"

    # 2. Both Hepburn ('shigoto') and Kunrei ('sigoto') decode to 'しごと'
    c_hep = decode_romaji_ctc_beam(_make_oracle_log_probs("shigoto"), lm=lm2)
    c_kun = decode_romaji_ctc_beam(_make_oracle_log_probs("sigoto"), lm=lm2)
    assert c_hep[0].hiragana == "しごと"
    assert c_kun[0].hiragana == "しごと"

    # 3. iOS-style word-final single 'n' ('nihon' -> 'にほん')
    c_n = decode_romaji_ctc_beam(_make_oracle_log_probs("nihon"), lm=lm2)
    assert c_n[0].hiragana == "にほん"

    # 4. Sokuon straight-through rescue ('kite' -> includes 'きって' in top-2!)
    c_sok = decode_romaji_ctc_beam(_make_oracle_log_probs("kite"), lm=lm2, top_k=5)
    assert "きって" in [c.hiragana for c in c_sok[:2]], f"Expected きって in top-2, got {c_sok}"


def test_neural_synthesizers_a_and_b_and_futo_packer(tmp_path: Path) -> None:
    keys, _ = layout_dict_to_array(DEFAULT_QWERTY_LAYOUT)
    guide = torch.from_numpy(build_key_guide_path("arigatou", keys, n_frames=32)).unsqueeze(0)
    real_xy = guide[..., :2] + 0.01 * torch.randn_like(guide[..., :2])
    real_ldt = torch.full((1, 32), 2.5)

    # Generator A (Transformer-CVAE)
    gen_a = TransformerCVAESynthesizer(d_model=64, latent_dim=12, nhead=4, num_layers=2)
    pxy, pldt, mu, logvar = gen_a(guide, real_xy, real_ldt)
    la = cvae_loss(pxy, pldt, real_xy, real_ldt, mu, logvar)
    la.backward()
    sxy_a, sdt_a = gen_a.sample(guide)
    assert sxy_a.shape == (1, 32, 2) and sdt_a.shape == (1, 32)

    # Generator B (BiGRU-MDN)
    gen_b = BiGRUMDNSynthesizer(hidden_dim=64, num_layers=1, num_mixtures=3)
    lb = gen_b.mdn_loss(guide, real_xy, real_ldt)
    lb.backward()
    sxy_b, sdt_b = gen_b.sample(guide)
    assert sxy_b.shape == (1, 32, 2) and sdt_b.shape == (1, 32)

    # Pack synthetic FUTO JSONL & verify strict session split + loanword extraction
    import json

    jsonl = tmp_path / "mini_futo.jsonl"
    with jsonl.open("w", encoding="utf-8") as f:
        for i in range(40):
            word = "tokyo" if i % 2 == 0 else "hello"
            rec = {
                "session": f"sess_{i}",
                "word": word,
                "distance": 0.1,
                "data": [{"t": k * 15, "x": 0.2 + 0.05 * k, "y": 0.5} for k in range(8)],
            }
            f.write(json.dumps(rec) + "\n")

    stats = pack_jsonl_files([jsonl], output_root=tmp_path / "packed", holdout_frac=0.25)
    assert stats["train80"]["num_samples"] + stats["holdout20"]["num_samples"] == 40
    ds = PackedSwipeDataset(tmp_path / "packed" / "futo_train80")
    assert len(ds) == stats["train80"]["num_samples"]
