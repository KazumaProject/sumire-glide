#include "sumire_glide.hpp"

#include <cstring>
#include <string>

using namespace sumire::glide;

extern "C" {

void* sg_create(const char* sgm_path, const char* slm_path) {
    auto* eng = new GlideEngine();
    if (!eng->load_models(sgm_path ? sgm_path : "", slm_path ? slm_path : "")) {
        delete eng;
        return nullptr;
    }
    return eng;
}

void sg_destroy(void* handle) {
    delete static_cast<GlideEngine*>(handle);
}

void sg_set_layout(void* handle, const float* coords54, const uint8_t* mask27) {
    if (!handle || !coords54 || !mask27) return;
    LayoutGeometry g;
    std::memcpy(g.coords, coords54, sizeof(float) * kNumKeys * 2);
    std::memcpy(g.mask, mask27, sizeof(uint8_t) * kNumKeys);
    static_cast<GlideEngine*>(handle)->set_layout(g);
}

// Decodes swipe into UTF-8 text lines "hiragana\ttotal_score\tctc_score\n" written into out_buf.
// Returns number of bytes written (excluding null terminator), or -1 on error.
int sg_decode_swipe(
    void* handle,
    const float* packed_pts,
    int num_pts,
    int top_k,
    char* out_buf,
    int out_buf_size) {
    if (!handle || !packed_pts || num_pts <= 0 || !out_buf || out_buf_size <= 0) return -1;
    std::vector<TouchPoint> pts(num_pts);
    for (int i = 0; i < num_pts; ++i) {
        pts[i] = TouchPoint{packed_pts[i * 3 + 0], packed_pts[i * 3 + 1], packed_pts[i * 3 + 2]};
    }
    auto cands = static_cast<GlideEngine*>(handle)->decode_swipe(pts.data(), num_pts, top_k);
    std::string res;
    for (const auto& c : cands) {
        res += c.hiragana + "\t" + std::to_string(c.total_score) + "\t" + std::to_string(c.ctc_score) + "\n";
    }
    int n = static_cast<int>(res.size());
    if (n >= out_buf_size) n = out_buf_size - 1;
    std::memcpy(out_buf, res.data(), n);
    out_buf[n] = '\0';
    return n;
}

}  // extern "C"
