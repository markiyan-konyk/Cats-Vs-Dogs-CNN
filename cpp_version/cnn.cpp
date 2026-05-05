#include "cnn.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>


static void write_u32_le(std::ostream& f, uint32_t v) {
    uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu),
    };
    f.write(reinterpret_cast<const char*>(b), 4);
}

static uint32_t read_u32_le(std::istream& f) {
    uint8_t b[4];
    f.read(reinterpret_cast<char*>(b), 4);
    if (f.gcount() != 4) throw std::runtime_error("read_u32_le: short read");
    return static_cast<uint32_t>(b[0])
         | (static_cast<uint32_t>(b[1]) << 8)
         | (static_cast<uint32_t>(b[2]) << 16)
         | (static_cast<uint32_t>(b[3]) << 24);
}


CNN::CNN(Config cfg) : cfg_(std::move(cfg)) {
    build_params_();
}


void CNN::build_params_() {
    std::mt19937 rng(static_cast<uint32_t>(cfg_.seed));

    const int n_stages = static_cast<int>(cfg_.conv_channels.size());
    conv_W_.clear(); conv_b_.clear();
    conv_dW_.clear(); conv_db_.clear();
    conv_vW_.clear(); conv_vb_.clear();
    conv_W_.reserve(n_stages);
    conv_b_.reserve(n_stages);

    int prev_c = cfg_.in_shape[2];

    // He init for layers followed by ReLU: N(0, sqrt(2 / fan_in)).
    for (int i = 0; i < n_stages; ++i) {
        const int c_out = cfg_.conv_channels[i];
        const int fan_in = 3 * 3 * prev_c;
        const float scale = std::sqrt(2.0f / static_cast<float>(fan_in));
        std::normal_distribution<float> nd(0.0f, scale);

        Tensor W({3, 3, prev_c, c_out});
        for (float& v : W.data) v = nd(rng);
        Tensor b({c_out});

        conv_W_.push_back(std::move(W));
        conv_b_.push_back(std::move(b));
        conv_dW_.emplace_back(std::vector<int>{3, 3, prev_c, c_out});
        conv_db_.emplace_back(std::vector<int>{c_out});
        conv_vW_.emplace_back(std::vector<int>{3, 3, prev_c, c_out});
        conv_vb_.emplace_back(std::vector<int>{c_out});

        prev_c = c_out;
    }

    gap_channels_ = prev_c;

    // Smaller init scale for the final linear (no ReLU after it).
    {
        const float scale = std::sqrt(1.0f / static_cast<float>(gap_channels_));
        std::normal_distribution<float> nd(0.0f, scale);
        W_out_ = Tensor({gap_channels_, cfg_.n_classes});
        for (float& v : W_out_.data) v = nd(rng);
        b_out_ = Tensor({cfg_.n_classes});

        dW_out_ = Tensor({gap_channels_, cfg_.n_classes});
        db_out_ = Tensor({cfg_.n_classes});
        vW_out_ = Tensor({gap_channels_, cfg_.n_classes});
        vb_out_ = Tensor({cfg_.n_classes});
    }
}


size_t CNN::num_params() const {
    size_t total = 0;
    for (const Tensor& t : conv_W_) total += t.size();
    for (const Tensor& t : conv_b_) total += t.size();
    total += W_out_.size() + b_out_.size();
    return total;
}


Tensor CNN::forward(const Tensor& X) {
    const int n_stages = static_cast<int>(cfg_.conv_channels.size());

    conv_in_.assign(n_stages, Tensor{});
    relu_masks_.assign(n_stages, std::vector<uint8_t>{});
    pool_masks_.assign(n_stages > 0 ? n_stages - 1 : 0,
                       std::vector<uint8_t>{});

    Tensor a = X;
    for (int s = 0; s < n_stages; ++s) {
        const Tensor& Wk = conv_W_[s];
        const Tensor& bk = conv_b_[s];

        const int N = a.shape[0];
        const int H = a.shape[1];
        const int Wd = a.shape[2];
        const int Cout = Wk.shape[3];

        conv_in_[s] = a;

        Tensor z({N, H, Wd, Cout});
        conv2d_forward(a, Wk, bk, z, 1, 1);

        // Capture relu mask before relu_forward_inplace overwrites z.
        relu_masks_[s].resize(z.size());
        for (size_t i = 0; i < z.size(); ++i) {
            relu_masks_[s][i] = z.data[i] > 0.0f ? 1 : 0;
        }
        relu_forward_inplace(z);

        if (s < n_stages - 1) {
            Tensor pool({N, H / 2, Wd / 2, Cout});
            maxpool2d_forward(z, pool, pool_masks_[s], 2);
            a = std::move(pool);
        } else {
            a = std::move(z);
        }
    }

    gap_in_shape_ = a.shape;
    const int N = a.shape[0];
    const int H = a.shape[1];
    const int Wd = a.shape[2];
    const int C = a.shape[3];

    gap_ = Tensor({N, C});
    const float inv_hw = 1.0f / static_cast<float>(H * Wd);
    for (int n = 0; n < N; ++n) {
        float* out_row = gap_.data.data() + static_cast<size_t>(n) * C;
        for (int c = 0; c < C; ++c) out_row[c] = 0.0f;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < Wd; ++x) {
                const float* src = a.data.data()
                    + (((static_cast<size_t>(n) * H + y) * Wd) + x) * C;
                for (int c = 0; c < C; ++c) out_row[c] += src[c];
            }
        }
        for (int c = 0; c < C; ++c) out_row[c] *= inv_hw;
    }

    Tensor logits({N, cfg_.n_classes});
    matmul(gap_, W_out_, logits);
    add_bias_last_dim(logits, b_out_);
    return logits;
}


float CNN::loss(const Tensor& logits,
                const std::vector<int64_t>& y,
                Tensor& probs_out) const {
    return softmax_crossentropy(logits, y, probs_out);
}


void CNN::backward(const Tensor& probs, const std::vector<int64_t>& y) {
    const int N = probs.shape[0];
    const int K = probs.shape[1];
    const float invN = 1.0f / static_cast<float>(N);
    const int n_stages = static_cast<int>(cfg_.conv_channels.size());

    // Fused softmax + CE: dL/dlogits = (probs - onehot) / N.
    Tensor dlogits(probs.shape);
    std::memcpy(dlogits.data.data(), probs.data.data(),
                probs.size() * sizeof(float));
    for (int n = 0; n < N; ++n) {
        dlogits.data[static_cast<size_t>(n) * K + y[n]] -= 1.0f;
    }
    for (float& v : dlogits.data) v *= invN;

    matmul_AT_B(gap_, dlogits, dW_out_);
    db_out_.zero();
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            db_out_.data[k] += dlogits.data[static_cast<size_t>(n) * K + k];
        }
    }
    Tensor d_gap({N, gap_channels_});
    matmul_A_BT(dlogits, W_out_, d_gap);

    // GAP backward: every spatial position gets an equal share of d_gap[n, c].
    const int gH = gap_in_shape_[1];
    const int gW = gap_in_shape_[2];
    const int gC = gap_in_shape_[3];
    const float inv_hw = 1.0f / static_cast<float>(gH * gW);
    Tensor d_next(gap_in_shape_);
    for (int n = 0; n < N; ++n) {
        const float* src = d_gap.data.data() + static_cast<size_t>(n) * gC;
        for (int y_ = 0; y_ < gH; ++y_) {
            for (int x_ = 0; x_ < gW; ++x_) {
                float* dst = d_next.data.data()
                    + (((static_cast<size_t>(n) * gH + y_) * gW) + x_) * gC;
                for (int c = 0; c < gC; ++c) dst[c] = src[c] * inv_hw;
            }
        }
    }

    for (int s = n_stages - 1; s >= 0; --s) {
        const Tensor& Wk = conv_W_[s];
        const Tensor& conv_in = conv_in_[s];
        const std::vector<uint8_t>& rmask = relu_masks_[s];

        Tensor dz_relu;
        if (s < n_stages - 1) {
            const std::vector<uint8_t>& pmask = pool_masks_[s];
            const int dN  = d_next.shape[0];
            const int dHp = d_next.shape[1];
            const int dWp = d_next.shape[2];
            const int dCp = d_next.shape[3];
            dz_relu = Tensor({dN, dHp * 2, dWp * 2, dCp});
            maxpool2d_backward(d_next, pmask, dz_relu, 2);
        } else {
            dz_relu = std::move(d_next);
        }

        for (size_t i = 0; i < dz_relu.size(); ++i) {
            if (!rmask[i]) dz_relu.data[i] = 0.0f;
        }

        Tensor dX(conv_in.shape);
        conv2d_backward(dz_relu, conv_in, Wk,
                        dX, conv_dW_[s], conv_db_[s], 1, 1);

        d_next = std::move(dX);
    }
}


void CNN::step(float lr, float momentum) {
    auto sgd = [&](Tensor& p, Tensor& g, Tensor& v) {
        const size_t n = p.size();
        for (size_t i = 0; i < n; ++i) {
            v.data[i] = momentum * v.data[i] - lr * g.data[i];
            p.data[i] += v.data[i];
        }
    };
    for (size_t s = 0; s < conv_W_.size(); ++s) {
        sgd(conv_W_[s], conv_dW_[s], conv_vW_[s]);
        sgd(conv_b_[s], conv_db_[s], conv_vb_[s]);
    }
    sgd(W_out_, dW_out_, vW_out_);
    sgd(b_out_, db_out_, vb_out_);
}


// File format. Two versions are recognized on read; only v3 is written.
//
// Header (both versions):
//   0    magic = "CNNMODEL"          (8 bytes)
//   8    version (u32)
//   12   in_shape H, W, C            (3 x u32)
//   24   n_classes                   (u32)
//   28   num_conv_stages             (u32)
//   32   conv_channels               (u32 x num_conv_stages)
//
// v3 body: raw float32 payload in this order, sizes derived from the header:
//   conv_W_[0..n-1].data, conv_b_[0..n-1].data, W_out_.data, b_out_.data.
//
// v2 body (legacy): num_tensors (u32), then per tensor:
//   name_len (u32), name (ASCII), ndim (u32), shape (u32 x ndim), data (f32).
// We accept v2 so the model.bin trained before this rewrite still loads.

static const char MAGIC[8] = {'C','N','N','M','O','D','E','L'};
static const uint32_t VERSION = 3;


void CNN::save(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("CNN::save: cannot open " + path);

    f.write(MAGIC, 8);
    write_u32_le(f, VERSION);
    for (int d : cfg_.in_shape) write_u32_le(f, static_cast<uint32_t>(d));
    write_u32_le(f, static_cast<uint32_t>(cfg_.n_classes));
    write_u32_le(f, static_cast<uint32_t>(cfg_.conv_channels.size()));
    for (int c : cfg_.conv_channels) write_u32_le(f, static_cast<uint32_t>(c));

    auto write_tensor = [&](const Tensor& t) {
        f.write(reinterpret_cast<const char*>(t.data.data()),
                static_cast<std::streamsize>(t.size() * sizeof(float)));
    };
    for (const Tensor& t : conv_W_) write_tensor(t);
    for (const Tensor& t : conv_b_) write_tensor(t);
    write_tensor(W_out_);
    write_tensor(b_out_);

    if (!f) throw std::runtime_error("CNN::save: write failed on " + path);
}


// Pull a tensor's worth of floats out of the stream. Throws on short read.
static void read_floats(std::istream& f, Tensor& dst) {
    f.read(reinterpret_cast<char*>(dst.data.data()),
           static_cast<std::streamsize>(dst.size() * sizeof(float)));
    if (static_cast<size_t>(f.gcount()) != dst.size() * sizeof(float)) {
        throw std::runtime_error("CNN::load: truncated tensor data");
    }
}


CNN CNN::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("CNN::load: cannot open " + path);

    char magic[8];
    f.read(magic, 8);
    if (f.gcount() != 8 || std::memcmp(magic, MAGIC, 8) != 0) {
        throw std::runtime_error("CNN::load: bad magic");
    }
    const uint32_t version = read_u32_le(f);
    if (version != 2 && version != 3) {
        throw std::runtime_error("CNN::load: unsupported version");
    }

    Config cfg;
    for (int i = 0; i < 3; ++i) cfg.in_shape[i] = static_cast<int>(read_u32_le(f));
    cfg.n_classes = static_cast<int>(read_u32_le(f));
    const uint32_t num_stages = read_u32_le(f);
    cfg.conv_channels.resize(num_stages);
    for (uint32_t i = 0; i < num_stages; ++i) {
        cfg.conv_channels[i] = static_cast<int>(read_u32_le(f));
    }

    CNN model(cfg);

    if (version == 3) {
        for (Tensor& t : model.conv_W_) read_floats(f, t);
        for (Tensor& t : model.conv_b_) read_floats(f, t);
        read_floats(f, model.W_out_);
        read_floats(f, model.b_out_);
        return model;
    }

    // v2: dispatch each named tensor into its slot. Names are
    // "W{i}", "b{i}" for i in [1..n_stages], plus "W_out" / "b_out".
    const uint32_t num_tensors = read_u32_le(f);
    for (uint32_t t_i = 0; t_i < num_tensors; ++t_i) {
        const uint32_t name_len = read_u32_le(f);
        std::string name(name_len, '\0');
        f.read(name.data(), static_cast<std::streamsize>(name_len));
        if (static_cast<uint32_t>(f.gcount()) != name_len) {
            throw std::runtime_error("CNN::load: truncated name");
        }
        const uint32_t ndim = read_u32_le(f);
        std::vector<int> shape(ndim);
        for (uint32_t d = 0; d < ndim; ++d) {
            shape[d] = static_cast<int>(read_u32_le(f));
        }

        Tensor* dst = nullptr;
        if (name == "W_out")      dst = &model.W_out_;
        else if (name == "b_out") dst = &model.b_out_;
        else if (name.size() >= 2 && (name[0] == 'W' || name[0] == 'b')) {
            const int idx = std::stoi(name.substr(1)) - 1;
            if (idx >= 0 && idx < static_cast<int>(model.conv_W_.size())) {
                dst = name[0] == 'W' ? &model.conv_W_[idx]
                                     : &model.conv_b_[idx];
            }
        }
        if (!dst) throw std::runtime_error("CNN::load: unknown param " + name);
        if (dst->shape != shape) {
            throw std::runtime_error("CNN::load: shape mismatch for " + name);
        }
        read_floats(f, *dst);
    }
    return model;
}
