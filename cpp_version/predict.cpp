#define STB_IMAGE_IMPLEMENTATION
#include "../stb_image.h"

#include "cnn.hpp"
#include "tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;


// Area-averaging resize ported from data.cpp so training and inference
// preprocess identically. Input is interleaved RGB uint8.
static void resize_area_rgb(const uint8_t* in, int iw, int ih,
                            uint8_t* out, int ow, int oh) {
    const double sx = static_cast<double>(iw) / ow;
    const double sy = static_cast<double>(ih) / oh;
    for (int oy = 0; oy < oh; ++oy) {
        const double y0 = oy * sy;
        const double y1 = y0 + sy;
        const int iy0 = static_cast<int>(std::floor(y0));
        const int iy1 = std::min(ih, static_cast<int>(std::ceil(y1)));
        for (int ox = 0; ox < ow; ++ox) {
            const double x0 = ox * sx;
            const double x1 = x0 + sx;
            const int ix0 = static_cast<int>(std::floor(x0));
            const int ix1 = std::min(iw, static_cast<int>(std::ceil(x1)));

            double accR = 0.0, accG = 0.0, accB = 0.0, accW = 0.0;
            for (int y = iy0; y < iy1; ++y) {
                const double wy = std::min<double>(y + 1, y1)
                                - std::max<double>(y, y0);
                if (wy <= 0.0) continue;
                for (int x = ix0; x < ix1; ++x) {
                    const double wx = std::min<double>(x + 1, x1)
                                    - std::max<double>(x, x0);
                    if (wx <= 0.0) continue;
                    const double w = wx * wy;
                    const uint8_t* p = in + (static_cast<size_t>(y) * iw + x) * 3;
                    accR += p[0] * w;
                    accG += p[1] * w;
                    accB += p[2] * w;
                    accW += w;
                }
            }
            uint8_t* q = out + (static_cast<size_t>(oy) * ow + ox) * 3;
            q[0] = static_cast<uint8_t>(std::lround(accR / accW));
            q[1] = static_cast<uint8_t>(std::lround(accG / accW));
            q[2] = static_cast<uint8_t>(std::lround(accB / accW));
        }
    }
}


static Tensor preprocess(const fs::path& path, int out_size) {
    int w = 0, h = 0, c = 0;
    uint8_t* pix = stbi_load(path.string().c_str(), &w, &h, &c, 3);
    if (!pix) {
        throw std::runtime_error("stbi_load failed: " + path.string());
    }

    const int M = std::max(w, h);
    std::vector<uint8_t> canvas(static_cast<size_t>(M) * M * 3, 0);
    const int off_x = (M - w) / 2;
    const int off_y = (M - h) / 2;
    for (int y = 0; y < h; ++y) {
        uint8_t* dst = canvas.data()
                     + (static_cast<size_t>(off_y + y) * M + off_x) * 3;
        const uint8_t* src = pix + static_cast<size_t>(y) * w * 3;
        std::memcpy(dst, src, static_cast<size_t>(w) * 3);
    }
    stbi_image_free(pix);

    std::vector<uint8_t> resized(static_cast<size_t>(out_size) * out_size * 3);
    resize_area_rgb(canvas.data(), M, M, resized.data(), out_size, out_size);

    Tensor X({1, out_size, out_size, 3});
    const float inv = 1.0f / 255.0f;
    for (size_t i = 0; i < resized.size(); ++i) {
        X.data[i] = static_cast<float>(resized[i]) * inv;
    }
    return X;
}


static bool has_image_ext(const fs::path& p) {
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return ext == ".jpg" || ext == ".jpeg";
}

static void softmax_inplace(Tensor& t) {
    const int N = t.shape[0];
    const int K = t.shape[1];
    for (int i = 0; i < N; ++i) {
        float* row = t.data.data() + static_cast<size_t>(i) * K;
        float m = row[0];
        for (int k = 1; k < K; ++k) if (row[k] > m) m = row[k];
        float denom = 0.0f;
        for (int k = 0; k < K; ++k) {
            row[k] = std::exp(row[k] - m);
            denom += row[k];
        }
        const float inv = 1.0f / denom;
        for (int k = 0; k < K; ++k) row[k] *= inv;
    }
}


int main() {
    const fs::path here = "cpp_version";
    const fs::path model_path = here / "model.bin";
    if (!fs::exists(model_path)) {
        std::cerr << "model file not found: " << model_path
                  << "\nRun the trainer first.\n";
        return 1;
    }

    std::cout << "loading model from " << model_path << "...\n";
    CNN model = CNN::load(model_path.string());

    std::vector<fs::path> jpgs;
    for (const auto& entry : fs::directory_iterator(here)) {
        if (entry.is_regular_file() && has_image_ext(entry.path())) {
            jpgs.push_back(entry.path());
        }
    }
    std::sort(jpgs.begin(), jpgs.end());

    if (jpgs.empty()) {
        std::cout << "no .jpg files found in " << here << "\n";
        return 0;
    }

    const char* const LABELS[] = { "cat", "dog" };
    const int out_size = model.config().in_shape[0];

    for (const auto& path : jpgs) {
        try {
            Tensor X = preprocess(path, out_size);
            Tensor logits = model.forward(X);
            softmax_inplace(logits);

            int best = 0;
            float bestv = logits.data[0];
            for (int k = 1; k < logits.shape[1]; ++k) {
                if (logits.data[k] > bestv) { bestv = logits.data[k]; best = k; }
            }
            std::cout << path.filename().string() << ": "
                      << LABELS[best]
                      << "  (cat=" << logits.data[0]
                      << "  dog=" << logits.data[1] << ")\n";
        } catch (const std::exception& e) {
            std::cerr << path.filename().string() << ": error - " << e.what() << "\n";
        }
    }
    return 0;
}
