#include "data_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>


// File format (from data.cpp, little-endian):
//   [uint32 num_images][uint32 size][uint32 channels][raw uint8 NHWC bytes...]

static uint32_t read_u32_le(std::istream& f) {
    uint8_t buf[4];
    f.read(reinterpret_cast<char*>(buf), 4);
    if (f.gcount() != 4) {
        throw std::runtime_error("read_u32_le: short read");
    }
    return static_cast<uint32_t>(buf[0])
         | (static_cast<uint32_t>(buf[1]) << 8)
         | (static_cast<uint32_t>(buf[2]) << 16)
         | (static_cast<uint32_t>(buf[3]) << 24);
}

Dataset load_class(const std::string& path, int64_t label) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("load_class: cannot open " + path);

    const uint32_t n    = read_u32_le(f);
    const uint32_t size = read_u32_le(f);
    const uint32_t ch   = read_u32_le(f);

    const size_t per_img = static_cast<size_t>(size) * size * ch;
    const size_t total   = static_cast<size_t>(n) * per_img;

    Dataset ds;
    ds.N = static_cast<int>(n);
    ds.H = static_cast<int>(size);
    ds.W = static_cast<int>(size);
    ds.C = static_cast<int>(ch);
    ds.data.resize(total);
    ds.labels.assign(n, label);

    // Chunked read: on Windows MSVCRT a single std::istream::read() above
    // ~INT_MAX silently stops short, and each .bin can exceed 2 GB.
    constexpr size_t CHUNK = static_cast<size_t>(1) << 28;  // 256 MiB
    size_t read_so_far = 0;
    while (read_so_far < total) {
        const size_t want = std::min(CHUNK, total - read_so_far);
        f.read(reinterpret_cast<char*>(ds.data.data()) + read_so_far,
               static_cast<std::streamsize>(want));
        const size_t got = static_cast<size_t>(f.gcount());
        if (got != want) {
            throw std::runtime_error("load_class: truncated data in " + path);
        }
        read_so_far += got;
    }
    return ds;
}


Split load_dataset(const std::string& cats_path,
                   const std::string& dogs_path,
                   double test_frac,
                   uint64_t seed) {
    Dataset cats = load_class(cats_path, 0);
    Dataset dogs = load_class(dogs_path, 1);

    if (cats.H != dogs.H || cats.W != dogs.W || cats.C != dogs.C) {
        throw std::runtime_error("load_dataset: class geometry mismatch");
    }

    const int H = cats.H, W = cats.W, C = cats.C;
    const size_t per_img = static_cast<size_t>(H) * W * C;
    const int N = cats.N + dogs.N;

    std::vector<int> idx(N);
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::shuffle(idx.begin(), idx.end(), rng);

    const int n_test  = static_cast<int>(std::llround(N * test_frac));
    const int n_train = N - n_test;

    Split out;
    out.test.N = n_test;   out.test.H = H;  out.test.W = W;  out.test.C = C;
    out.test.data.resize(static_cast<size_t>(n_test) * per_img);
    out.test.labels.resize(n_test);

    out.train.N = n_train; out.train.H = H; out.train.W = W; out.train.C = C;
    out.train.data.resize(static_cast<size_t>(n_train) * per_img);
    out.train.labels.resize(n_train);

    auto copy_idx = [&](int src_linear, uint8_t* dst_img, int64_t& dst_label) {
        const bool is_cat = src_linear < cats.N;
        const int local   = is_cat ? src_linear : src_linear - cats.N;
        const Dataset& src = is_cat ? cats : dogs;
        std::memcpy(dst_img,
                    src.data.data() + static_cast<size_t>(local) * per_img,
                    per_img);
        dst_label = src.labels[local];
    };

    for (int i = 0; i < n_test; ++i) {
        copy_idx(idx[i],
                 out.test.data.data() + static_cast<size_t>(i) * per_img,
                 out.test.labels[i]);
    }
    for (int i = 0; i < n_train; ++i) {
        copy_idx(idx[n_test + i],
                 out.train.data.data() + static_cast<size_t>(i) * per_img,
                 out.train.labels[i]);
    }
    return out;
}


void flip_horizontal_inplace(uint8_t* img, int H, int W, int C) {
    const size_t row = static_cast<size_t>(W) * C;
    for (int y = 0; y < H; ++y) {
        uint8_t* r = img + static_cast<size_t>(y) * row;
        for (int x = 0; x < W / 2; ++x) {
            uint8_t* a = r + static_cast<size_t>(x) * C;
            uint8_t* b = r + static_cast<size_t>(W - 1 - x) * C;
            for (int c = 0; c < C; ++c) std::swap(a[c], b[c]);
        }
    }
}


void rotate(const uint8_t* in, uint8_t* out,
            int H, int W, int C, double angle_deg) {
    const double theta = angle_deg * (3.14159265358979323846 / 180.0);
    const double cos_t = std::cos(theta);
    const double sin_t = std::sin(theta);
    const double cx = (W - 1) / 2.0;
    const double cy = (H - 1) / 2.0;
    const size_t row = static_cast<size_t>(W) * C;

    for (int y = 0; y < H; ++y) {
        const double yc = y - cy;
        uint8_t* dst_row = out + static_cast<size_t>(y) * row;
        for (int x = 0; x < W; ++x) {
            const double xc = x - cx;
            // Inverse map: ask each output pixel where it came from in the input.
            const double x_src = cos_t * xc + sin_t * yc + cx;
            const double y_src = -sin_t * xc + cos_t * yc + cy;

            if (x_src < 0 || x_src > W - 1 || y_src < 0 || y_src > H - 1) {
                uint8_t* dst = dst_row + static_cast<size_t>(x) * C;
                for (int c = 0; c < C; ++c) dst[c] = 0;
                continue;
            }

            const int x0 = static_cast<int>(std::floor(x_src));
            const int y0 = static_cast<int>(std::floor(y_src));
            const int x1 = std::min(W - 1, x0 + 1);
            const int y1 = std::min(H - 1, y0 + 1);
            const double wx = x_src - x0;
            const double wy = y_src - y0;
            const double w00 = (1.0 - wx) * (1.0 - wy);
            const double w10 = wx * (1.0 - wy);
            const double w01 = (1.0 - wx) * wy;
            const double w11 = wx * wy;

            const uint8_t* p00 = in + (static_cast<size_t>(y0) * W + x0) * C;
            const uint8_t* p10 = in + (static_cast<size_t>(y0) * W + x1) * C;
            const uint8_t* p01 = in + (static_cast<size_t>(y1) * W + x0) * C;
            const uint8_t* p11 = in + (static_cast<size_t>(y1) * W + x1) * C;
            uint8_t* dst = dst_row + static_cast<size_t>(x) * C;
            for (int c = 0; c < C; ++c) {
                const double v = w00 * p00[c] + w10 * p10[c]
                               + w01 * p01[c] + w11 * p11[c];
                const double clamped = std::max(0.0, std::min(255.0, std::round(v)));
                dst[c] = static_cast<uint8_t>(clamped);
            }
        }
    }
}


void augment(const uint8_t* in, uint8_t* out, uint8_t* scratch,
             int H, int W, int C,
             std::mt19937& rng,
             double flip_p, double rot_p, double max_angle_deg) {
    std::uniform_real_distribution<double> U(0.0, 1.0);
    std::uniform_real_distribution<double> A(-max_angle_deg, max_angle_deg);

    const size_t bytes = static_cast<size_t>(H) * W * C;
    const bool do_flip = U(rng) < flip_p;
    const bool do_rot  = U(rng) < rot_p;

    uint8_t* stage = do_rot ? scratch : out;
    std::memcpy(stage, in, bytes);
    if (do_flip) flip_horizontal_inplace(stage, H, W, C);
    if (do_rot) rotate(stage, out, H, W, C, A(rng));
}


void augment_batch(const uint8_t* in, uint8_t* out,
                   int N, int H, int W, int C,
                   std::mt19937& rng,
                   double flip_p, double rot_p, double max_angle_deg) {
    const size_t per = static_cast<size_t>(H) * W * C;
    std::vector<uint8_t> scratch(per);
    for (int n = 0; n < N; ++n) {
        augment(in + n * per,
                out + n * per,
                scratch.data(),
                H, W, C, rng,
                flip_p, rot_p, max_angle_deg);
    }
}
