// One-shot preprocessor. Letterbox every JPG onto a square canvas
// the size of the largest image in the set, then box-filter resize
// down to 128x128 and append the raw bytes to mod_data/<class>.bin.
//
// File format per class, little-endian:
//   [u32 num_images][u32 size][u32 channels][raw NHWC uint8 ...]
//
// Build: g++ -O2 -std=c++17 data.cpp -o data.exe

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static constexpr int OUT_SIZE = 128;
static constexpr int CHANNELS = 3;

struct ImgMeta {
    std::string path;
    int w;
    int h;
};

// Box-filter resize: each output pixel is the area-weighted average
// of the input pixels it covers. Picked because nearest-neighbour
// looks awful on ~10x downscales and bilinear is also wrong for that.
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
                    const uint8_t* p = in
                        + (static_cast<size_t>(y) * iw + x) * 3;
                    accR += p[0] * w;
                    accG += p[1] * w;
                    accB += p[2] * w;
                    accW += w;
                }
            }
            uint8_t* q = out + (static_cast<size_t>(oy) * ow + ox) * 3;
            // accW is always > 0: every output pixel covers a positive
            // input region as long as both sides have at least one row.
            q[0] = static_cast<uint8_t>(std::lround(accR / accW));
            q[1] = static_cast<uint8_t>(std::lround(accG / accW));
            q[2] = static_cast<uint8_t>(std::lround(accB / accW));
        }
    }
}

static std::vector<ImgMeta> scan_folder(const fs::path& dir) {
    std::vector<ImgMeta> out;
    if (!fs::exists(dir)) {
        std::cerr << "missing folder: " << dir << "\n";
        return out;
    }
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (!entry.is_regular_file()) continue;
        auto ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(),
                       [](unsigned char c) { return std::tolower(c); });
        if (ext != ".jpg" && ext != ".jpeg") continue;

        const std::string p = entry.path().string();
        int w = 0, h = 0, c = 0;
        if (stbi_info(p.c_str(), &w, &h, &c) && w > 0 && h > 0) {
            out.push_back({p, w, h});
        } else {
            std::cerr << "skip (unreadable header): " << p << "\n";
        }
    }
    return out;
}

static void process_class(const std::vector<ImgMeta>& imgs,
                          int max_dim,
                          const fs::path& out_path) {
    std::ofstream fout(out_path, std::ios::binary);
    if (!fout) {
        std::cerr << "cannot open output: " << out_path << "\n";
        return;
    }

    // Reserve header slot; rewrite num_images at the end.
    uint32_t n = 0;
    uint32_t size = OUT_SIZE;
    uint32_t ch = CHANNELS;
    fout.write(reinterpret_cast<const char*>(&n), sizeof(n));
    fout.write(reinterpret_cast<const char*>(&size), sizeof(size));
    fout.write(reinterpret_cast<const char*>(&ch), sizeof(ch));

    std::vector<uint8_t> canvas(static_cast<size_t>(max_dim) * max_dim * CHANNELS, 0);
    std::vector<uint8_t> resized(static_cast<size_t>(OUT_SIZE) * OUT_SIZE * CHANNELS, 0);

    size_t done = 0;
    for (const auto& m : imgs) {
        int w = 0, h = 0, c = 0;
        uint8_t* pix = stbi_load(m.path.c_str(), &w, &h, &c, CHANNELS);
        if (!pix) {
            std::cerr << "skip (decode fail): " << m.path << "\n";
            continue;
        }
        if (w > max_dim || h > max_dim) {
            // Shouldn't happen — scan saw a different size. Skip defensively.
            stbi_image_free(pix);
            std::cerr << "skip (size mismatch): " << m.path << "\n";
            continue;
        }

        std::fill(canvas.begin(), canvas.end(), uint8_t{0});
        const int off_x = (max_dim - w) / 2;
        const int off_y = (max_dim - h) / 2;
        for (int y = 0; y < h; ++y) {
            uint8_t* dst = canvas.data()
                + (static_cast<size_t>(off_y + y) * max_dim + off_x) * CHANNELS;
            const uint8_t* src = pix + static_cast<size_t>(y) * w * CHANNELS;
            std::memcpy(dst, src, static_cast<size_t>(w) * CHANNELS);
        }
        stbi_image_free(pix);

        resize_area_rgb(canvas.data(), max_dim, max_dim,
                        resized.data(), OUT_SIZE, OUT_SIZE);

        fout.write(reinterpret_cast<const char*>(resized.data()),
                   static_cast<std::streamsize>(resized.size()));
        ++n;

        if (++done % 500 == 0) {
            std::cout << "  " << done << "/" << imgs.size() << "\n";
        }
    }

    fout.seekp(0);
    fout.write(reinterpret_cast<const char*>(&n), sizeof(n));
    fout.close();
    std::cout << "wrote " << n << " images -> " << out_path << "\n";
}

int main() {
    const fs::path root = ".";
    const fs::path data = root / "data";
    const fs::path mod  = root / "mod_data";
    fs::create_directories(mod);

    std::cout << "scanning Cats...\n";
    auto cats = scan_folder(data / "Cats");
    std::cout << "scanning Dogs...\n";
    auto dogs = scan_folder(data / "Dogs");
    std::cout << "cats: " << cats.size()
              << "  dogs: " << dogs.size() << "\n";

    int max_dim = 0;
    for (const auto& m : cats) max_dim = std::max({max_dim, m.w, m.h});
    for (const auto& m : dogs) max_dim = std::max({max_dim, m.w, m.h});
    if (max_dim == 0) {
        std::cerr << "no readable images found.\n";
        return 1;
    }
    std::cout << "max dimension across all images: " << max_dim << "\n";

    std::cout << "processing cats...\n";
    process_class(cats, max_dim, mod / "cats.bin");
    std::cout << "processing dogs...\n";
    process_class(dogs, max_dim, mod / "dogs.bin");

    std::cout << "done.\n";
    return 0;
}
