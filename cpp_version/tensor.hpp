#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

// Row-major float32 tensor. Shape is a vector of ints; conv / pool
// helpers assume NHWC.

struct Tensor {
    std::vector<int> shape;
    std::vector<float> data;

    Tensor() = default;
    explicit Tensor(std::vector<int> s);

    size_t size() const;
    void fill(float v);
    void zero();

    int dim(size_t i) const { return shape[i]; }
    int ndim() const { return static_cast<int>(shape.size()); }

    static Tensor zeros(std::vector<int> s);
};

// 2D matmul. C(M,N) = A(M,K) * B(K,N). Caller sizes C.
void matmul(const Tensor& A, const Tensor& B, Tensor& C);
// A(K,M).T * B(K,N) -> C(M,N).
void matmul_AT_B(const Tensor& A, const Tensor& B, Tensor& C);
// A(M,K) * B(P,K).T -> C(M,P).
void matmul_A_BT(const Tensor& A, const Tensor& B, Tensor& C);

void relu_forward_inplace(Tensor& X);
void relu_backward(const Tensor& dout, const Tensor& z, Tensor& dX);

// Broadcast-add a (C,) bias across the last axis of X.
void add_bias_last_dim(Tensor& X, const Tensor& b);

// Zero-pad H, W of an NHWC tensor. Caller sizes Xp to {N, H+2p, W+2p, C}.
void pad2d_nhwc(const Tensor& X, Tensor& Xp, int pad);

// Conv2D NHWC: X (N,H,W,C_in), W (kh,kw,C_in,C_out), b (C_out).
// Caller sizes out. H_out = (H + 2*pad - kh) / stride + 1.
void conv2d_forward(const Tensor& X, const Tensor& W, const Tensor& b,
                    Tensor& out, int stride, int pad);

void conv2d_backward(const Tensor& dout, const Tensor& X, const Tensor& W,
                     Tensor& dX, Tensor& dW, Tensor& db,
                     int stride, int pad);

// Non-overlapping max-pool, stride == size. `mask` is X.size() bytes,
// 1 at every per-block max position (ties keep all tied positions).
void maxpool2d_forward(const Tensor& X, Tensor& out,
                       std::vector<uint8_t>& mask, int size);

void maxpool2d_backward(const Tensor& dout,
                        const std::vector<uint8_t>& mask,
                        Tensor& dX, int size);

// Fused softmax + cross-entropy. logits (N,K), y (N,). Writes softmax
// into probs. Returns mean loss.
float softmax_crossentropy(const Tensor& logits,
                           const std::vector<int64_t>& y,
                           Tensor& probs);
