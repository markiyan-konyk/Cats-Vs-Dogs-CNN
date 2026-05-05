#pragma once

#include "tensor.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

// Same shape of network as the Python version, just with smaller channel
// counts because the hand-rolled C++ conv loops are noticeably slower than
// numpy + BLAS and the compute budget is tighter (default 8/16/32 here vs
// 16/32/64 in python_version/cnn.py).

class CNN {
public:
    struct Config {
        std::array<int, 3> in_shape{128, 128, 3};
        int n_classes = 2;
        std::vector<int> conv_channels{8, 16, 32};
        uint64_t seed = 0;
    };

    explicit CNN(Config cfg);

    Tensor forward(const Tensor& X);
    float loss(const Tensor& logits,
               const std::vector<int64_t>& y,
               Tensor& probs_out) const;
    void backward(const Tensor& probs, const std::vector<int64_t>& y);
    void step(float lr, float momentum = 0.9f);

    const Config& config() const { return cfg_; }
    size_t num_params() const;

    void save(const std::string& path) const;
    static CNN load(const std::string& path);

private:
    Config cfg_;

    // Parameters: one entry per conv stage, then a single classifier head.
    // Parallel vectors (W, b, gradient, velocity) are easier to scan than
    // a string-keyed map, and the order is fixed by build_params_().
    std::vector<Tensor> conv_W_, conv_b_;
    std::vector<Tensor> conv_dW_, conv_db_;
    std::vector<Tensor> conv_vW_, conv_vb_;

    Tensor W_out_, b_out_;
    Tensor dW_out_, db_out_;
    Tensor vW_out_, vb_out_;

    // Forward state needed by backward(). Sized at forward() time.
    std::vector<Tensor> conv_in_;                   // input fed into each conv stage
    std::vector<std::vector<uint8_t>> relu_masks_;  // one per conv stage, post-z>0
    std::vector<std::vector<uint8_t>> pool_masks_;  // n_stages - 1 of them
    Tensor gap_;                                    // (N, C) post-GAP activations
    std::vector<int> gap_in_shape_;
    int gap_channels_ = 0;

    void build_params_();
};
