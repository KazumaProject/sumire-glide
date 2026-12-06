#include "sumire_glide.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace sumire::glide;

namespace {

bool read_f32_file(const std::string& path, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    auto sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz / 4));
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

LayoutGeometry make_default_qwerty() {
    LayoutGeometry g;
    const char* r0 = "qwertyuiop";
    const char* r1 = "asdfghjkl";
    const char* r2 = "zxcvbnm";
    auto set_key = [&](char ch, float x, float y) {
        int idx = (ch == '-') ? 26 : (ch - 'a');
        g.coords[idx * 2 + 0] = x;
        g.coords[idx * 2 + 1] = y;
        g.mask[idx] = 1;
    };
    for (int i = 0; r0[i]; ++i) set_key(r0[i], (i + 0.5f) / 10.0f, 1.0f / 6.0f);
    for (int i = 0; r1[i]; ++i) set_key(r1[i], (i + 1.0f) / 10.0f, 3.0f / 6.0f);
    for (int i = 0; r2[i]; ++i) set_key(r2[i], (i + 2.0f) / 10.0f, 5.0f / 6.0f);
    set_key('-', 0.95f, 5.0f / 6.0f);
    return g;
}

std::vector<float> make_oracle_log_probs(const std::string& romaji, int frames_per_char = 3) {
    std::vector<int> seq;
    for (char ch : romaji) {
        seq.push_back(0);
        int cid = (ch == '-') ? 27 : (ch - 'a' + 1);
        for (int k = 0; k < frames_per_char; ++k) seq.push_back(cid);
    }
    seq.push_back(0);

    std::vector<float> lp(seq.size() * kVocabSize, 0.0f);
    for (size_t t = 0; t < seq.size(); ++t) {
        float logits[kVocabSize];
        float max_l = -10.0f;
        for (int v = 0; v < kVocabSize; ++v) {
            logits[v] = (v == seq[t]) ? 6.0f : -10.0f;
            if (logits[v] > max_l) max_l = logits[v];
        }
        float sum_e = 0.0f;
        for (int v = 0; v < kVocabSize; ++v) sum_e += std::exp(logits[v] - max_l);
        float lz = max_l + std::log(sum_e);
        for (int v = 0; v < kVocabSize; ++v) lp[t * kVocabSize + v] = logits[v] - lz;
    }
    return lp;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "Usage: test_cpp_parity <sgm_path> <slm_path> <pts.f32> <ref_feats.f32> <ref_logprobs.f32>\n";
        return 2;
    }

    const std::string sgm_path = argv[1];
    const std::string slm_path = argv[2];
    const std::string pts_path = argv[3];
    const std::string ref_feats_path = argv[4];
    const std::string ref_lp_path = argv[5];

    std::vector<float> raw_pts, ref_feats, ref_lp;
    if (!read_f32_file(pts_path, raw_pts) ||
        !read_f32_file(ref_feats_path, ref_feats) ||
        !read_f32_file(ref_lp_path, ref_lp)) {
        std::cerr << "Failed to load reference vectors\n";
        return 1;
    }

    int n_pts = static_cast<int>(raw_pts.size() / 3);
    std::vector<TouchPoint> pts(n_pts);
    for (int i = 0; i < n_pts; ++i) {
        pts[i] = TouchPoint{raw_pts[i * 3], raw_pts[i * 3 + 1], raw_pts[i * 3 + 2]};
    }

    // 1. Verify feature extraction parity vs Python
    float feats[kMaxFrames * kFeatureDim];
    int n_frames = extract_features(pts.data(), n_pts, feats);
    int ref_frames = static_cast<int>(ref_feats.size() / kFeatureDim);
    if (n_frames != ref_frames) {
        std::cerr << "Frame count mismatch: cpp=" << n_frames << " py=" << ref_frames << "\n";
        return 1;
    }
    float max_feat_diff = 0.0f;
    for (size_t i = 0; i < ref_feats.size(); ++i) {
        max_feat_diff = std::max(max_feat_diff, std::fabs(feats[i] - ref_feats[i]));
    }
    std::printf("[Parity] Feature extraction max_abs_diff = %.6f (frames=%d)\n", max_feat_diff, n_frames);
    if (max_feat_diff > 1e-4f) {
        std::cerr << "FAIL: Feature parity exceeded 1e-4!\n";
        return 1;
    }

    // 2. Verify 1D-TCN + 2D-DCT Spectral Head parity vs PyTorch INT8 reference
    SgmTcnModel sgm;
    if (!sgm.load_from_file(sgm_path)) {
        std::cerr << "FAIL: Could not load SGM: " << sgm_path << "\n";
        return 1;
    }
    LayoutGeometry layout = make_default_qwerty();
    std::vector<float> basis;
    compute_dct_basis(layout, sgm.dct_nx(), sgm.dct_ny(), basis);

    std::vector<float> cpp_lp;
    if (!sgm.forward_log_probs(feats, n_frames, basis.data(), layout.mask, cpp_lp)) {
        std::cerr << "FAIL: forward_log_probs failed\n";
        return 1;
    }
    float max_lp_diff = 0.0f;
    for (size_t i = 0; i < ref_lp.size(); ++i) {
        max_lp_diff = std::max(max_lp_diff, std::fabs(cpp_lp[i] - ref_lp[i]));
    }
    std::printf("[Parity] 1D-TCN + DCT log_probs max_abs_diff = %.6f\n", max_lp_diff);
    if (max_lp_diff > 1e-3f) {
        std::cerr << "FAIL: TCN log_probs parity exceeded 1e-3!\n";
        return 1;
    }

    // 3. Verify SLM loading & Japanese Synchronized Beam Search on REAL KKC .slm!
    SlmLanguageModel slm;
    if (!slm.load_from_file(slm_path)) {
        std::cerr << "FAIL: Could not load SLM: " << slm_path << "\n";
        return 1;
    }

    struct Case { const char* romaji; const char* expected; bool top2; };
    Case cases[] = {
        {"kyouha", "きょうは", false},
        {"shigoto", "しごと", false},
        {"sigoto", "しごと", false},
        {"nihon", "にほん", false},
        {"kite", "きって", true},
    };
    for (const auto& tc : cases) {
        auto lp = make_oracle_log_probs(tc.romaji, 3);
        int tf = static_cast<int>(lp.size() / kVocabSize);
        auto cands = decode_romaji_ctc_beam(lp.data(), tf, &slm, BeamConfig{}, 5);
        bool ok = false;
        int limit = tc.top2 ? 2 : 1;
        for (int i = 0; i < std::min(limit, static_cast<int>(cands.size())); ++i) {
            if (cands[i].hiragana == tc.expected) ok = true;
        }
        std::printf("[Beam] %-8s -> top1=%s (expect=%s) %s\n",
                    tc.romaji,
                    cands.empty() ? "<empty>" : cands[0].hiragana.c_str(),
                    tc.expected,
                    ok ? "PASS" : "FAIL");
        if (!ok) return 1;
    }

    // 4. Latency Benchmark (single-threaded ARM64 NEON: features + 1D-TCN + beam search)
    constexpr int kIters = 100;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < kIters; ++it) {
        int nf = extract_features(pts.data(), n_pts, feats);
        sgm.forward_log_probs(feats, nf, basis.data(), layout.mask, cpp_lp);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double enc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;

    auto oracle_lp = make_oracle_log_probs("arigatou", 4);
    int oracle_f = static_cast<int>(oracle_lp.size() / kVocabSize);
    auto b0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < kIters; ++it) {
        volatile size_t sz = decode_romaji_ctc_beam(oracle_lp.data(), oracle_f, &slm, BeamConfig{}, 8).size();
        (void)sz;
    }
    auto b1 = std::chrono::high_resolution_clock::now();
    double beam_ms = std::chrono::duration<double, std::milli>(b1 - b0).count() / kIters;

    std::printf("[Latency] Features + 1D-TCN + DCT (%d frames): %.2f ms | Sync Beam Search (real 100K-word SLM): %.2f ms | Total: %.2f ms\n",
                n_frames, enc_ms, beam_ms, enc_ms + beam_ms);
    return 0;
}
