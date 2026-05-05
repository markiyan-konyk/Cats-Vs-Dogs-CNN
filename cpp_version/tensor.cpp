#include "tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>


Tensor::Tensor(std::vector<int> s) : shape(std::move(s)) {
    size_t n = 1;
    for (int d : shape) n *= static_cast<size_t>(d);
    data.assign(n, 0.0f);
}

size_t Tensor::size() const {
    size_t n = 1;
    for (int d : shape) n *= static_cast<size_t>(d);
    return n;
}

void Tensor::fill(float v) {
    std::fill(data.begin(), data.end(), v);
}

void Tensor::zero() {
    std::fill(data.begin(), data.end(), 0.0f);
}

Tensor Tensor::zeros(std::vector<int> s) {
    return Tensor(std::move(s));
}


void matmul(const Tensor& A, const Tensor& B, Tensor& C) {
    const int M = A.shape[0];
    const int K = A.shape[1];
    const int N = B.shape[1];

    const float* a = A.data.data();
    const float* b = B.data.data();
    float* c = C.data.data();
    std::fill(C.data.begin(), C.data.end(), 0.0f);

    for (int i = 0; i < M; ++i) {
        const float* a_row = a + static_cast<size_t>(i) * K;
        float* c_row = c + static_cast<size_t>(i) * N;
        for (int k = 0; k < K; ++k) {
            const float aik = a_row[k];
            const float* b_row = b + static_cast<size_t>(k) * N;
            for (int j = 0; j < N; ++j) {
                c_row[j] += aik * b_row[j];
            }
        }
    }
}


void matmul_AT_B(const Tensor& A, const Tensor& B, Tensor& C) {
    // C(M,N) = A(K,M).T * B(K,N).
    const int K = A.shape[0];
    const int M = A.shape[1];
    const int N = B.shape[1];

    const float* a = A.data.data();
    const float* b = B.data.data();
    float* c = C.data.data();
    std::fill(C.data.begin(), C.data.end(), 0.0f);

    for (int k = 0; k < K; ++k) {
        const float* a_row = a + static_cast<size_t>(k) * M;
        const float* b_row = b + static_cast<size_t>(k) * N;
        for (int m = 0; m < M; ++m) {
            const float akm = a_row[m];
            float* c_row = c + static_cast<size_t>(m) * N;
            for (int n = 0; n < N; ++n) {
                c_row[n] += akm * b_row[n];
            }
        }
    }
}


void matmul_A_BT(const Tensor& A, const Tensor& B, Tensor& C) {
    // C(M,P) = A(M,K) * B(P,K).T.
    const int M = A.shape[0];
    const int K = A.shape[1];
    const int P = B.shape[0];

    const float* a = A.data.data();
    const float* b = B.data.data();
    float* c = C.data.data();

    for (int m = 0; m < M; ++m) {
        const float* a_row = a + static_cast<size_t>(m) * K;
        float* c_row = c + static_cast<size_t>(m) * P;
        for (int p = 0; p < P; ++p) {
            const float* b_row = b + static_cast<size_t>(p) * K;
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += a_row[k] * b_row[k];
            c_row[p] = acc;
        }
    }
}


void relu_forward_inplace(Tensor& X) {
    for (float& v : X.data) {
        if (v < 0.0f) v = 0.0f;
    }
}

void relu_backward(const Tensor& dout, const Tensor& z, Tensor& dX) {
    const size_t n = z.size();
    for (size_t i = 0; i < n; ++i) {
        dX.data[i] = z.data[i] > 0.0f ? dout.data[i] : 0.0f;
    }
}


void add_bias_last_dim(Tensor& X, const Tensor& b) {
    const int C = b.shape[0];
    const size_t total = X.size();
    const size_t outer = total / static_cast<size_t>(C);
    float* x = X.data.data();
    const float* bb = b.data.data();
    for (size_t o = 0; o < outer; ++o) {
        float* row = x + o * C;
        for (int c = 0; c < C; ++c) row[c] += bb[c];
    }
}


void pad2d_nhwc(const Tensor& X, Tensor& Xp, int pad) {
    const int N = X.shape[0], H = X.shape[1], W = X.shape[2], C = X.shape[3];
    const int Hp = H + 2 * pad, Wp = W + 2 * pad;

    Xp.zero();
    const size_t row_bytes = static_cast<size_t>(W) * C * sizeof(float);
    for (int n = 0; n < N; ++n) {
        for (int y = 0; y < H; ++y) {
            const float* src =
                X.data.data()
                + ((static_cast<size_t>(n) * H + y) * W) * C;
            float* dst =
                Xp.data.data()
                + ((static_cast<size_t>(n) * Hp + (y + pad)) * Wp + pad) * C;
            std::memcpy(dst, src, row_bytes);
        }
    }
}


void conv2d_forward(const Tensor& X, const Tensor& W, const Tensor& b,
                    Tensor& out, int stride, int pad) {
    const int N    = X.shape[0];
    const int H    = X.shape[1];
    const int Win  = X.shape[2];
    const int Cin  = X.shape[3];
    const int kh   = W.shape[0];
    const int kw   = W.shape[1];
    const int Cout = W.shape[3];
    const int Hout = (H + 2 * pad - kh) / stride + 1;
    const int Wout = (Win + 2 * pad - kw) / stride + 1;

    Tensor Xp;
    const float* x_ptr;
    int xH, xW;
    if (pad > 0) {
        Xp = Tensor({N, H + 2 * pad, Win + 2 * pad, Cin});
        pad2d_nhwc(X, Xp, pad);
        x_ptr = Xp.data.data();
        xH = H + 2 * pad;
        xW = Win + 2 * pad;
    } else {
        x_ptr = X.data.data();
        xH = H;
        xW = Win;
    }

    out.zero();
    float* out_ptr = out.data.data();
    const float* w_ptr = W.data.data();

    const size_t x_stride_n = static_cast<size_t>(xH) * xW * Cin;
    const size_t x_stride_h = static_cast<size_t>(xW) * Cin;
    const size_t x_stride_w = static_cast<size_t>(Cin);
    const size_t o_stride_n = static_cast<size_t>(Hout) * Wout * Cout;
    const size_t o_stride_h = static_cast<size_t>(Wout) * Cout;
    const size_t o_stride_w = static_cast<size_t>(Cout);
    const size_t w_stride_i = static_cast<size_t>(kw) * Cin * Cout;
    const size_t w_stride_j = static_cast<size_t>(Cin) * Cout;

    // Loop over kernel positions (i, j); the inner work is a (Cin) -> (Cout)
    // mat-vec at every output spatial location. Same trick as the numpy version.
    for (int n = 0; n < N; ++n) {
        for (int oy = 0; oy < Hout; ++oy) {
            for (int ox = 0; ox < Wout; ++ox) {
                float* o_pix = out_ptr + n * o_stride_n
                                       + oy * o_stride_h
                                       + ox * o_stride_w;
                for (int i = 0; i < kh; ++i) {
                    const int iy = oy * stride + i;
                    for (int j = 0; j < kw; ++j) {
                        const int ix = ox * stride + j;
                        const float* x_pix = x_ptr + n * x_stride_n
                                                   + iy * x_stride_h
                                                   + ix * x_stride_w;
                        const float* w_ij = w_ptr + i * w_stride_i
                                                  + j * w_stride_j;
                        for (int ci = 0; ci < Cin; ++ci) {
                            const float xv = x_pix[ci];
                            const float* w_row = w_ij + ci * Cout;
                            for (int co = 0; co < Cout; ++co) {
                                o_pix[co] += xv * w_row[co];
                            }
                        }
                    }
                }
            }
        }
    }

    add_bias_last_dim(out, b);
}


void conv2d_backward(const Tensor& dout, const Tensor& X, const Tensor& W,
                     Tensor& dX, Tensor& dW, Tensor& db,
                     int stride, int pad) {
    const int N    = X.shape[0];
    const int H    = X.shape[1];
    const int Win  = X.shape[2];
    const int Cin  = X.shape[3];
    const int kh   = W.shape[0];
    const int kw   = W.shape[1];
    const int Cout = W.shape[3];
    const int Hout = dout.shape[1];
    const int Wout = dout.shape[2];

    Tensor Xp, dXp;
    int xH, xW;
    if (pad > 0) {
        Xp  = Tensor({N, H + 2 * pad, Win + 2 * pad, Cin});
        dXp = Tensor({N, H + 2 * pad, Win + 2 * pad, Cin});
        pad2d_nhwc(X, Xp, pad);
        xH = H + 2 * pad;
        xW = Win + 2 * pad;
    } else {
        dXp = Tensor({N, H, Win, Cin});
        xH = H;
        xW = Win;
    }
    const float* x_ptr = pad > 0 ? Xp.data.data() : X.data.data();
    float* dx_ptr = dXp.data.data();

    dW.zero();
    db.zero();

    const size_t x_stride_n = static_cast<size_t>(xH) * xW * Cin;
    const size_t x_stride_h = static_cast<size_t>(xW) * Cin;
    const size_t x_stride_w = static_cast<size_t>(Cin);
    const size_t d_stride_n = static_cast<size_t>(Hout) * Wout * Cout;
    const size_t d_stride_h = static_cast<size_t>(Wout) * Cout;
    const size_t d_stride_w = static_cast<size_t>(Cout);
    const size_t w_stride_i = static_cast<size_t>(kw) * Cin * Cout;
    const size_t w_stride_j = static_cast<size_t>(Cin) * Cout;

    const float* dout_ptr = dout.data.data();
    const float* w_ptr = W.data.data();
    float* dw_ptr = dW.data.data();
    float* dbp = db.data.data();

    for (int n = 0; n < N; ++n) {
        for (int oy = 0; oy < Hout; ++oy) {
            for (int ox = 0; ox < Wout; ++ox) {
                const float* d_pix = dout_ptr + n * d_stride_n
                                              + oy * d_stride_h
                                              + ox * d_stride_w;
                for (int co = 0; co < Cout; ++co) dbp[co] += d_pix[co];
                for (int i = 0; i < kh; ++i) {
                    const int iy = oy * stride + i;
                    for (int j = 0; j < kw; ++j) {
                        const int ix = ox * stride + j;
                        const float* x_pix = x_ptr + n * x_stride_n
                                                   + iy * x_stride_h
                                                   + ix * x_stride_w;
                        float* dx_pix = dx_ptr + n * x_stride_n
                                               + iy * x_stride_h
                                               + ix * x_stride_w;
                        float* dw_ij = dw_ptr + i * w_stride_i
                                              + j * w_stride_j;
                        const float* w_ij = w_ptr + i * w_stride_i
                                                  + j * w_stride_j;
                        for (int ci = 0; ci < Cin; ++ci) {
                            const float xv = x_pix[ci];
                            float* dw_row = dw_ij + ci * Cout;
                            const float* w_row = w_ij + ci * Cout;
                            float acc_dx = 0.0f;
                            for (int co = 0; co < Cout; ++co) {
                                dw_row[co] += xv * d_pix[co];
                                acc_dx     += d_pix[co] * w_row[co];
                            }
                            dx_pix[ci] += acc_dx;
                        }
                    }
                }
            }
        }
    }

    if (pad > 0) {
        const size_t row_bytes = static_cast<size_t>(Win) * Cin * sizeof(float);
        for (int n = 0; n < N; ++n) {
            for (int y = 0; y < H; ++y) {
                const float* src =
                    dXp.data.data()
                    + ((static_cast<size_t>(n) * xH + (y + pad)) * xW + pad) * Cin;
                float* dst =
                    dX.data.data()
                    + ((static_cast<size_t>(n) * H + y) * Win) * Cin;
                std::memcpy(dst, src, row_bytes);
            }
        }
    } else {
        std::memcpy(dX.data.data(), dx_ptr,
                    dX.size() * sizeof(float));
    }
}


void maxpool2d_forward(const Tensor& X, Tensor& out,
                       std::vector<uint8_t>& mask, int size) {
    const int N = X.shape[0], H = X.shape[1], W = X.shape[2], C = X.shape[3];
    const int Hp = H / size, Wp = W / size;
    mask.assign(X.size(), 0);

    const float* xd = X.data.data();
    float* od = out.data.data();
    uint8_t* md = mask.data();

    const size_t x_stride_n = static_cast<size_t>(H) * W * C;
    const size_t x_stride_h = static_cast<size_t>(W) * C;
    const size_t o_stride_n = static_cast<size_t>(Hp) * Wp * C;
    const size_t o_stride_h = static_cast<size_t>(Wp) * C;

    for (int n = 0; n < N; ++n) {
        for (int py = 0; py < Hp; ++py) {
            for (int px = 0; px < Wp; ++px) {
                float* out_vec = od + n * o_stride_n
                                    + py * o_stride_h
                                    + px * static_cast<size_t>(C);
                for (int c = 0; c < C; ++c) {
                    float m = -std::numeric_limits<float>::infinity();
                    for (int dy = 0; dy < size; ++dy) {
                        for (int dx = 0; dx < size; ++dx) {
                            const size_t idx = n * x_stride_n
                                             + (py * size + dy) * x_stride_h
                                             + (px * size + dx) * static_cast<size_t>(C)
                                             + c;
                            if (xd[idx] > m) m = xd[idx];
                        }
                    }
                    out_vec[c] = m;
                }
                for (int c = 0; c < C; ++c) {
                    const float m = out_vec[c];
                    for (int dy = 0; dy < size; ++dy) {
                        for (int dx = 0; dx < size; ++dx) {
                            const size_t idx = n * x_stride_n
                                             + (py * size + dy) * x_stride_h
                                             + (px * size + dx) * static_cast<size_t>(C)
                                             + c;
                            md[idx] = xd[idx] == m ? 1 : 0;
                        }
                    }
                }
            }
        }
    }
}


void maxpool2d_backward(const Tensor& dout,
                        const std::vector<uint8_t>& mask,
                        Tensor& dX, int size) {
    const int N = dX.shape[0], H = dX.shape[1], W = dX.shape[2], C = dX.shape[3];
    const int Hp = H / size, Wp = W / size;

    dX.zero();
    const float* dd = dout.data.data();
    float* dxd = dX.data.data();
    const uint8_t* md = mask.data();

    const size_t x_stride_n = static_cast<size_t>(H) * W * C;
    const size_t x_stride_h = static_cast<size_t>(W) * C;
    const size_t d_stride_n = static_cast<size_t>(Hp) * Wp * C;
    const size_t d_stride_h = static_cast<size_t>(Wp) * C;

    for (int n = 0; n < N; ++n) {
        for (int py = 0; py < Hp; ++py) {
            for (int px = 0; px < Wp; ++px) {
                const float* d_vec = dd + n * d_stride_n
                                        + py * d_stride_h
                                        + px * static_cast<size_t>(C);
                for (int dy = 0; dy < size; ++dy) {
                    for (int dx = 0; dx < size; ++dx) {
                        const size_t base = n * x_stride_n
                                          + (py * size + dy) * x_stride_h
                                          + (px * size + dx) * static_cast<size_t>(C);
                        for (int c = 0; c < C; ++c) {
                            if (md[base + c]) dxd[base + c] += d_vec[c];
                        }
                    }
                }
            }
        }
    }
}


float softmax_crossentropy(const Tensor& logits,
                           const std::vector<int64_t>& y,
                           Tensor& probs) {
    const int N = logits.shape[0];
    const int K = logits.shape[1];

    const float* lg = logits.data.data();
    float* pr = probs.data.data();
    double loss_sum = 0.0;

    for (int i = 0; i < N; ++i) {
        const float* row = lg + static_cast<size_t>(i) * K;
        float* prow = pr + static_cast<size_t>(i) * K;
        // Subtract per-row max for numerical stability.
        float m = row[0];
        for (int k = 1; k < K; ++k) if (row[k] > m) m = row[k];
        float denom = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float e = std::exp(row[k] - m);
            prow[k] = e;
            denom += e;
        }
        const float inv_denom = 1.0f / denom;
        for (int k = 0; k < K; ++k) prow[k] *= inv_denom;

        const int64_t yi = y[i];
        if (yi < 0 || yi >= K) {
            throw std::out_of_range("softmax_crossentropy: label out of range");
        }
        loss_sum += -std::log(static_cast<double>(prow[yi]) + 1e-12);
    }
    return static_cast<float>(loss_sum / N);
}
