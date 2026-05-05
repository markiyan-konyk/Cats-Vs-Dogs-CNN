#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <vector>

struct Dataset {
    std::vector<uint8_t> data;     // (N * H * W * C) raw uint8, NHWC
    std::vector<int64_t> labels;   // (N,)
    int N = 0;
    int H = 0;
    int W = 0;
    int C = 0;
};

struct Split {
    Dataset train;
    Dataset test;
};

Dataset load_class(const std::string& path, int64_t label);

Split load_dataset(const std::string& cats_path,
                   const std::string& dogs_path,
                   double test_frac,
                   uint64_t seed);

void flip_horizontal_inplace(uint8_t* img, int H, int W, int C);

// Rotate (H, W, C) image about its center into `out`. Bilinear,
// out-of-bounds filled with zero. Positive angle is counter-clockwise.
void rotate(const uint8_t* in, uint8_t* out,
            int H, int W, int C, double angle_deg);

// Independently flip (prob flip_p) and rotate (prob rot_p, angle in
// [-max_angle_deg, +max_angle_deg]). `scratch` must be at least H*W*C bytes.
void augment(const uint8_t* in, uint8_t* out, uint8_t* scratch,
             int H, int W, int C,
             std::mt19937& rng,
             double flip_p = 0.5,
             double rot_p = 0.5,
             double max_angle_deg = 90.0);

void augment_batch(const uint8_t* in, uint8_t* out,
                   int N, int H, int W, int C,
                   std::mt19937& rng,
                   double flip_p = 0.5,
                   double rot_p = 0.5,
                   double max_angle_deg = 90.0);
