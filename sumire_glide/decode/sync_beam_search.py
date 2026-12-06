"""Romaji-to-Kana Synchronized CTC Prefix Beam Search (reference Python implementation).

Directly mirrors the target C++20 Sumire Lite decoder:
- Consumes [T, 28] log-probabilities from the 1D-TCN + 2D-DCT Spectral Head.
- Advances Romaji-to-Kana automaton on the fly (pruning phonotactically illegal strings).
- Merges equivalent orthographic variants ('shi' and 'si' both -> 'し') via logsumexp!
- Queries the `.slm` Hiragana 4-gram LM + Compact Reading Mini-Trie (allowing multi-morpheme
  loop transitions back to root for bunsetsu swipes like 'きょう+は', 'たべ+たい').
- Includes sokuon ('っ') rescue branches for iOS straight-through swipers and word-final
  single-'n' -> 'ん' EOS flush.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from sumire_glide.data_prep.build_kana_lm import EOS_ID, SumireKanaLM
from sumire_glide.data_prep.romaji_expander import HIRA_TO_ID
from sumire_glide.decode.romaji_automaton import (
    SOKUON_CONSONANTS,
    flush_romaji_eos,
    step_romaji,
)
from sumire_glide.synth.layout_aug import BLANK_ID, ID_TO_CHAR

NEG_INF = -1e30


def _logsumexp2(a: float, b: float) -> float:
    if a <= NEG_INF * 0.5:
        return b
    if b <= NEG_INF * 0.5:
        return a
    m = a if a > b else b
    return m + math.log(math.exp(a - m) + math.exp(b - m))


@dataclass
class BeamConfig:
    beam_width: int = 32
    top_chars_per_frame: int = 6
    lm_weight: float = 0.45
    trie_in_dict_bonus: float = 0.35
    trie_oov_penalty: float = -0.90
    segment_restart_penalty: float = -0.45
    sokuon_rescue_penalty: float = -1.35
    length_bonus: float = 0.15


@dataclass
class KanaCandidate:
    hiragana: str
    total_score: float
    ctc_score: float
    lm_score: float


def _advance_trie_and_lm(
    hiragana: str,
    emitted: str,
    trie_node: int,
    lm: Optional[SumireKanaLM],
    cfg: BeamConfig,
) -> List[Tuple[int, float]]:
    """Advance LM & Reading Mini-Trie over newly emitted Hiragana chars.

    Returns 1 or 2 (new_trie_node, delta_lm_and_dict_score) branches:
      - Continuing in current Trie node
      - Restarting at Trie root if current node is a valid word end (multi-morpheme bunsetsu!)
    """
    if not emitted:
        return [(trie_node, 0.0)]

    # Compute 4-gram LM delta over emitted Hiragana chars
    lm_delta = 0.0
    if lm is not None:
        hist = [HIRA_TO_ID[c] for c in hiragana[-3:] if c in HIRA_TO_ID]
        for ch in emitted:
            cid = HIRA_TO_ID.get(ch)
            if cid is not None:
                lm_delta += lm.score_char(hist, cid)
                hist.append(cid)
                if len(hist) > 3:
                    hist = hist[-3:]
    lm_score_delta = cfg.lm_weight * lm_delta + cfg.length_bonus * len(emitted)

    if lm is None:
        return [(0, lm_score_delta)]

    trie = lm.trie
    results: List[Tuple[int, float]] = []

    # Branch 1: Continue inside current morpheme
    if trie_node >= 0:
        nxt = trie.step_str(trie_node, emitted)
        if nxt >= 0:
            bonus = cfg.trie_in_dict_bonus * len(emitted)
            results.append((nxt, lm_score_delta + bonus))
        else:
            # Allow OOV fallback with penalty so proper nouns / slang never completely vanish
            results.append((-1, lm_score_delta + cfg.trie_oov_penalty))
    else:
        results.append((-1, lm_score_delta + cfg.trie_oov_penalty * 0.5))

    # Branch 2: Multi-morpheme word-boundary restart (e.g. 'きょう' [end] + 'は' [root->は])
    if trie_node > 0 and trie.is_word_end(trie_node):
        nxt_root = trie.step_str(0, emitted)
        if nxt_root >= 0:
            bonus = cfg.trie_in_dict_bonus * len(emitted) + cfg.segment_restart_penalty
            results.append((nxt_root, lm_score_delta + bonus))

    return results


def decode_romaji_ctc_beam(
    log_probs: np.ndarray,
    lm: Optional[SumireKanaLM] = None,
    cfg: Optional[BeamConfig] = None,
    top_k: int = 8,
) -> List[KanaCandidate]:
    """Run Romaji-to-Kana synchronized CTC prefix beam search on [T, 28] log-probs."""
    cfg = cfg or BeamConfig()
    t_len, vocab = log_probs.shape

    # Beam state key: (hiragana, pending_romaji, last_char_id, trie_node)
    # Value: [p_blank, p_nonblank, lm_score]
    beams: Dict[Tuple[str, str, int, int], List[float]] = {
        ("", "", 0, 0): [0.0, NEG_INF, 0.0]
    }

    def add_hyp(
        table: Dict[Tuple[str, str, int, int], List[float]],
        key: Tuple[str, str, int, int],
        pb: float,
        pnb: float,
        lm_s: float,
    ) -> None:
        cur = table.get(key)
        if cur is None:
            table[key] = [pb, pnb, lm_s]
        else:
            cur[0] = _logsumexp2(cur[0], pb)
            cur[1] = _logsumexp2(cur[1], pnb)
            if lm_s > cur[2]:
                cur[2] = lm_s

    for t in range(t_len):
        frame = log_probs[t]
        p_blank_t = float(frame[BLANK_ID])

        # Fast path: when CTC blank probability > 99.5% (log_prob > -0.005), skip non-blank expansion
        if p_blank_t > -0.005:
            next_beams = {}
            for key, (pb, pnb, lm_s) in beams.items():
                add_hyp(next_beams, key, _logsumexp2(pb, pnb) + p_blank_t, NEG_INF, lm_s)
            beams = next_beams
            continue

        # Select top non-blank candidate chars for speed
        char_scores = frame[1:]
        k_top = min(cfg.top_chars_per_frame, len(char_scores))
        top_idx = np.argpartition(char_scores, -k_top)[-k_top:]
        top_chars = [(int(i) + 1, float(char_scores[i])) for i in top_idx if char_scores[i] > -10.0]

        next_beams: Dict[Tuple[str, str, int, int], List[float]] = {}

        for (hira, pend, last_cid, tnode), (pb, pnb, lm_s) in beams.items():
            p_tot = _logsumexp2(pb, pnb)

            # 1. Blank transition (keeps state unchanged)
            add_hyp(next_beams, (hira, pend, last_cid, tnode), p_tot + p_blank_t, NEG_INF, lm_s)

            # 2. Non-blank character transitions
            for cid, lp_c in top_chars:
                ch = ID_TO_CHAR[cid]

                # 2a. CTC repeat collapse: emitting same char without intervening blank
                if cid == last_cid and pnb > NEG_INF * 0.5:
                    add_hyp(next_beams, (hira, pend, last_cid, tnode), NEG_INF, pnb + lp_c, lm_s)

                # 2b. New character emission:
                #     If cid == last_cid, only from pb (after a blank) -> genuine doubled key!
                #     If cid != last_cid, from both pb and pnb!
                src_p = pb if cid == last_cid else p_tot
                if src_p <= NEG_INF * 0.5:
                    continue

                transitions = step_romaji(pend, ch)
                for emitted, new_pend in transitions:
                    for new_tnode, delta_lm in _advance_trie_and_lm(hira, emitted, tnode, lm, cfg):
                        add_hyp(
                            next_beams,
                            (hira + emitted, new_pend, cid, new_tnode),
                            NEG_INF,
                            src_p + lp_c,
                            lm_s + delta_lm,
                        )

                # 2c. Sokuon ('っ') straight-through rescue branch:
                #     When starting a consonant cleanly (pend == ""), also allow emitting 'っ' + pend=ch
                #     with a learned penalty so straight-through swipes like 'k-i-t-e' can produce 'きって'!
                if pend == "" and ch in SOKUON_CONSONANTS and len(hira) > 0 and not hira.endswith("っ"):
                    for new_tnode, delta_lm in _advance_trie_and_lm(hira, "っ", tnode, lm, cfg):
                        if lm is not None and new_tnode < 0:
                            continue  # Only keep sokuon rescue if supported by dictionary trie!
                        add_hyp(
                            next_beams,
                            (hira + "っ", ch, cid, new_tnode),
                            NEG_INF,
                            src_p + lp_c + cfg.sokuon_rescue_penalty,
                            lm_s + delta_lm,
                        )

        # Prune to beam_width by combined CTC + LM score
        if len(next_beams) > cfg.beam_width:
            scored = sorted(
                next_beams.items(),
                key=lambda kv: _logsumexp2(kv[1][0], kv[1][1]) + kv[1][2],
                reverse=True,
            )[: cfg.beam_width]
            beams = dict(scored)
        else:
            beams = next_beams

    # End-of-swipe flush: resolve trailing 'n' -> 'ん', add EOS LM score, merge by final Hiragana!
    merged_final: Dict[str, Tuple[float, float, float]] = {}  # hira -> (total, ctc, lm)
    for (hira, pend, _last_cid, tnode), (pb, pnb, lm_s) in beams.items():
        ctc_s = _logsumexp2(pb, pnb)
        for flush_emit, eos_pen in flush_romaji_eos(pend):
            final_hira = hira + flush_emit
            if not final_hira:
                continue

            extra_lm = 0.0
            final_tnode = tnode
            if flush_emit:
                adv = _advance_trie_and_lm(hira, flush_emit, tnode, lm, cfg)
                best_adv = max(adv, key=lambda x: x[1])
                final_tnode, extra_lm = best_adv

            if lm is not None:
                hist = [HIRA_TO_ID[c] for c in final_hira[-3:] if c in HIRA_TO_ID]
                extra_lm += cfg.lm_weight * lm.score_char(hist, EOS_ID)
                # Reward hypotheses ending cleanly on a dictionary word boundary
                if final_tnode > 0 and lm.trie.is_word_end(final_tnode):
                    extra_lm += cfg.trie_in_dict_bonus

            tot_lm = lm_s + extra_lm + eos_pen
            tot_score = ctc_s + tot_lm

            prev = merged_final.get(final_hira)
            if prev is None:
                merged_final[final_hira] = (tot_score, ctc_s, tot_lm)
            else:
                new_ctc = _logsumexp2(prev[1], ctc_s)
                best_lm = max(prev[2], tot_lm)
                merged_final[final_hira] = (new_ctc + best_lm, new_ctc, best_lm)

    ranked = sorted(merged_final.items(), key=lambda kv: kv[1][0], reverse=True)[:top_k]
    return [
        KanaCandidate(hiragana=h, total_score=v[0], ctc_score=v[1], lm_score=v[2])
        for h, v in ranked
    ]


def greedy_decode_romaji(log_probs: np.ndarray) -> str:
    """Fast CTC greedy decode for pure spatial accuracy / CER benchmarking."""
    ids = np.argmax(log_probs, axis=-1).tolist()
    out: List[str] = []
    prev = BLANK_ID
    for cid in ids:
        if cid != BLANK_ID and cid != prev:
            if cid in ID_TO_CHAR:
                out.append(ID_TO_CHAR[cid])
        prev = cid
    return "".join(out)
