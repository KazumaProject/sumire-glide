#include "sumire_glide.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace sumire::glide;

namespace {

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

}  // namespace

// Batch C++20 evaluator for real trained .sgm + .slm models!
// Input TSV format (one swipe per line):
//   expected_hiragana \t x0,y0,dt0;x1,y1,dt1;...
int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: eval_cpp_model <sgm_path> <slm_path> <swipes.tsv>\n";
        return 2;
    }

    GlideEngine engine;
    if (!engine.load_models(argv[1], argv[2])) {
        std::cerr << "Failed to load models: " << argv[1] << " / " << argv[2] << "\n";
        return 1;
    }
    engine.set_layout(make_default_qwerty());

    std::ifstream in(argv[3]);
    if (!in) {
        std::cerr << "Failed to open input TSV: " << argv[3] << "\n";
        return 1;
    }

    int total = 0, top1 = 0, top3 = 0;
    double total_ms = 0.0;
    std::string line;
    while (std::getline(in, line)) {
        auto tab = line.find('\t');
        if (tab == std::string::npos) continue;
        std::string expected = line.substr(0, tab);
        std::string pts_str = line.substr(tab + 1);

        std::vector<TouchPoint> pts;
        std::stringstream ss(pts_str);
        std::string item;
        while (std::getline(ss, item, ';')) {
            if (item.empty()) continue;
            float x = 0, y = 0, dt = 0;
            if (std::sscanf(item.c_str(), "%f,%f,%f", &x, &y, &dt) == 3) {
                pts.push_back(TouchPoint{x, y, dt});
            }
        }
        if (pts.size() < 2) continue;

        auto t0 = std::chrono::high_resolution_clock::now();
        auto cands = engine.decode_swipe(pts.data(), static_cast<int>(pts.size()), 5);
        auto t1 = std::chrono::high_resolution_clock::now();
        total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        bool hit1 = !cands.empty() && cands[0].hiragana == expected;
        bool hit3 = false;
        for (size_t i = 0; i < std::min<size_t>(3, cands.size()); ++i) {
            if (cands[i].hiragana == expected) hit3 = true;
        }
        if (hit1) ++top1;
        if (hit3) ++top3;
        ++total;

        if (!hit1 && total <= 30) {
            std::printf("  [miss] expect=%s | pred=%s",
                        expected.c_str(),
                        cands.empty() ? "<none>" : cands[0].hiragana.c_str());
            if (cands.size() > 1) std::printf(", %s", cands[1].hiragana.c_str());
            if (cands.size() > 2) std::printf(", %s", cands[2].hiragana.c_str());
            std::printf("\n");
        }
    }

    if (total > 0) {
        std::printf(
            "\n=== C++20/NEON Real-Model Summary ===\n"
            "Samples: %d | Top-1: %.2f%% | Top-3: %.2f%% | Avg latency: %.2f ms/swipe\n",
            total,
            100.0 * top1 / total,
            100.0 * top3 / total,
            total_ms / total);
    }
    return 0;
}
