#include "cnn.hpp"
#include "data_loader.hpp"
#include "tensor.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>


constexpr int      BATCH_SIZE     = 64;
constexpr int      EPOCHS         = 10;
constexpr float    LR             = 1e-2f;
constexpr float    MOMENTUM       = 0.9f;
constexpr double   TEST_FRAC      = 0.2;
constexpr uint64_t SEED           = 0;
constexpr int      PROGRESS_EVERY = 50;

const std::string CATS_BIN  = "mod_data/cats.bin";
const std::string DOGS_BIN  = "mod_data/dogs.bin";
const std::string MODEL_OUT = "cpp_version/model.bin";


static void gather_uint8(const Dataset& ds,
                         const std::vector<int>& idx,
                         int start, int batch_size,
                         std::vector<uint8_t>& out) {
    const size_t per = static_cast<size_t>(ds.H) * ds.W * ds.C;
    out.resize(static_cast<size_t>(batch_size) * per);
    for (int i = 0; i < batch_size; ++i) {
        const int src = idx[start + i];
        std::memcpy(out.data() + static_cast<size_t>(i) * per,
                    ds.data.data() + static_cast<size_t>(src) * per,
                    per);
    }
}

static void to_tensor_normalized(const std::vector<uint8_t>& buf,
                                 int N, int H, int W, int C,
                                 Tensor& out) {
    if (out.shape != std::vector<int>{N, H, W, C}) {
        out = Tensor({N, H, W, C});
    }
    const float inv = 1.0f / 255.0f;
    const size_t n = buf.size();
    for (size_t i = 0; i < n; ++i) {
        out.data[i] = static_cast<float>(buf[i]) * inv;
    }
}

static void evaluate(CNN& model, const Dataset& ds, int batch_size,
                     float& mean_loss, float& accuracy) {
    double loss_sum = 0.0;
    int correct = 0;
    int total = 0;

    std::vector<uint8_t> batch_u8;
    Tensor X;
    Tensor probs;

    for (int start = 0; start < ds.N; start += batch_size) {
        const int bs = std::min(batch_size, ds.N - start);

        std::vector<int> idx(bs);
        std::iota(idx.begin(), idx.end(), start);
        gather_uint8(ds, idx, 0, bs, batch_u8);
        to_tensor_normalized(batch_u8, bs, ds.H, ds.W, ds.C, X);

        std::vector<int64_t> y(bs);
        for (int i = 0; i < bs; ++i) y[i] = ds.labels[start + i];

        Tensor logits = model.forward(X);
        if (probs.shape != logits.shape) probs = Tensor(logits.shape);
        const float l = model.loss(logits, y, probs);

        loss_sum += static_cast<double>(l) * bs;
        for (int i = 0; i < bs; ++i) {
            int best = 0;
            float bestv = probs.data[static_cast<size_t>(i) * logits.shape[1]];
            for (int k = 1; k < logits.shape[1]; ++k) {
                const float v = probs.data[static_cast<size_t>(i) * logits.shape[1] + k];
                if (v > bestv) { bestv = v; best = k; }
            }
            if (static_cast<int64_t>(best) == y[i]) ++correct;
        }
        total += bs;
    }
    mean_loss = static_cast<float>(loss_sum / total);
    accuracy = static_cast<float>(correct) / total;
}


int main() {
    using clock = std::chrono::steady_clock;
    std::cout << "loading dataset...\n";

    Split split = load_dataset(CATS_BIN, DOGS_BIN, TEST_FRAC, SEED);
    Dataset& train = split.train;
    Dataset& test  = split.test;
    std::cout << "  train: " << train.N
              << "   test: "  << test.N
              << "   shape per image: ("
              << train.H << ", " << train.W << ", " << train.C << ")\n";

    CNN::Config cfg;
    cfg.in_shape = {train.H, train.W, train.C};
    cfg.n_classes = 2;
    cfg.seed = SEED;
    CNN model(cfg);
    std::cout << "model parameters: " << model.num_params() << "\n";

    std::mt19937 rng(static_cast<uint32_t>(SEED + 1));

    std::vector<uint8_t> batch_u8, aug_u8;
    Tensor X;
    Tensor probs;

    for (int epoch = 1; epoch <= EPOCHS; ++epoch) {
        const auto t0 = clock::now();

        std::vector<int> order(train.N);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);

        double running_loss = 0.0;
        int running_correct = 0;
        int running_seen = 0;
        int batch_idx = 0;

        for (int start = 0; start < train.N; start += BATCH_SIZE) {
            const int bs = std::min(BATCH_SIZE, train.N - start);
            ++batch_idx;

            gather_uint8(train, order, start, bs, batch_u8);

            aug_u8.resize(batch_u8.size());
            augment_batch(batch_u8.data(), aug_u8.data(),
                          bs, train.H, train.W, train.C, rng);

            to_tensor_normalized(aug_u8, bs, train.H, train.W, train.C, X);

            std::vector<int64_t> y(bs);
            for (int i = 0; i < bs; ++i) y[i] = train.labels[order[start + i]];

            Tensor logits = model.forward(X);
            if (probs.shape != logits.shape) probs = Tensor(logits.shape);
            const float loss_val = model.loss(logits, y, probs);
            model.backward(probs, y);
            model.step(LR, MOMENTUM);

            running_loss += static_cast<double>(loss_val) * bs;
            for (int i = 0; i < bs; ++i) {
                int best = 0;
                float bv = probs.data[static_cast<size_t>(i) * logits.shape[1]];
                for (int k = 1; k < logits.shape[1]; ++k) {
                    const float v =
                        probs.data[static_cast<size_t>(i) * logits.shape[1] + k];
                    if (v > bv) { bv = v; best = k; }
                }
                if (static_cast<int64_t>(best) == y[i]) ++running_correct;
            }
            running_seen += bs;

            if (batch_idx % PROGRESS_EVERY == 0) {
                const double elapsed =
                    std::chrono::duration<double>(clock::now() - t0).count();
                std::cout << "  epoch " << epoch
                          << " batch " << batch_idx
                          << "  loss=" << (running_loss / running_seen)
                          << "  acc="  << (static_cast<double>(running_correct) / running_seen)
                          << "  elapsed=" << elapsed << "s\n";
            }
        }

        const double train_loss = running_loss / running_seen;
        const double train_acc  = static_cast<double>(running_correct) / running_seen;

        std::cout << "  evaluating on test set...\n";
        float test_loss = 0.0f, test_acc = 0.0f;
        evaluate(model, test, BATCH_SIZE, test_loss, test_acc);

        const double dt =
            std::chrono::duration<double>(clock::now() - t0).count();
        std::cout << "epoch " << epoch << " done  "
                  << "train_loss=" << train_loss
                  << "  train_acc=" << train_acc
                  << "   test_loss=" << test_loss
                  << "  test_acc=" << test_acc
                  << "   time=" << dt << "s\n";
    }

    model.save(MODEL_OUT);
    std::cout << "saved trained model -> " << MODEL_OUT << "\n";
    return 0;
}
