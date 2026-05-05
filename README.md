# Cats-Vs-Dogs-CNN

A small convolutional network that tells cats apart from dogs, written twice
from scratch, once in pure NumPy, once in pure C++. No PyTorch, no TensorFlow,
no Eigen, no BLAS, no OpenCV. The forward pass, the backward pass, the
augmentation, the resize filter, the save/load format, every line is in this repo.

I made this for me, not for production. I wanted to actually understand
convolution and backprop instead of just calling them, and I wanted an excuse
to put real time into both Python and C++ on the same problem so I could feel
the difference, and now I know for sure C++ is harder. If you're reading this as a recruiter or someone curious: this is a learning project.

It is not fast. Everything is single-threaded nested loops, so a full training
run takes about an hour (and that is on the low config you can see in the files, at which it reaches ~65% accuracy). To save you the wait I left the trained models in the
repo, drop a JPG of a cat or a dog next to either predict script and you can
try it without ever training anything.

## Quick try

```bash
# python: needs numpy + Pillow
python python_version/predict.py

# c++: build it once, then run
g++ -O2 -std=c++17 cpp_version/tensor.cpp cpp_version/cnn.cpp \
    cpp_version/predict.cpp -o cpp_version/predict.exe
./cpp_version/predict.exe
```

Both scripts pick up every `.jpg` / `.jpeg` sitting next to them, run inference,
and print one line per image with the predicted class and softmax
probabilities. JPEG only.

## What's in the repo and what isn't

In:

- The two implementations.
- The trained weights (`python_version/model.npz`, `cpp_version/model.bin`) so
  you don't have to retrain to try it.
- `stb_image.h` (Sean Barrett's public-domain JPEG decoder), bundled because
  that's how single-header libraries are meant to ship.

Out (gitignored):

- The raw dataset (~800 MB of JPGs).
- The preprocessed binaries in `mod_data/` (~1.2 GB).
- Built executables (`data.exe`, `cpp_version/train.exe`, `cpp_version/predict.exe`).
  Build them locally with the commands below; they're ~250 KB each so it's
  faster to recompile than to push them around.

## Layout

```
data/             You drop the cat / dog JPGs in here.
data.cpp          One-shot preprocessor — run once, writes mod_data/*.bin.
mod_data/         Preprocessed binaries that both trainers read.
python_version/   NumPy implementation + the trained model.npz.
cpp_version/      Hand-rolled C++ implementation + the trained model.bin.
stb_image.h       Sean Barrett's JPEG decoder (see credits).
```

A note on the two trainers: the network shape is the same on both sides
(3 conv stages, GAP head, softmax + cross-entropy), but the channel counts
differ. Python uses `(16, 32, 64)`; C++ uses `(8, 16, 32)`. NumPy's BLAS-backed
tensordot is much faster than my hand-written conv loops, so the C++ side
trades some capacity for a training run that finishes in the same ballpark of
time.

## Architecture

```
input  ->  Conv 3x3 + ReLU + MaxPool 2x2     × 2 stages
        -> Conv 3x3 + ReLU                    (last stage, no pool)
        -> Global Average Pool
        -> Linear -> 2 classes
loss:  softmax + cross-entropy (fused)
optim: SGD + momentum 0.9
augment: horizontal flip + random rotation
```

The one decision worth flagging: the classifier is a global average pool
followed by a single linear layer instead of a flatten + big MLP. That drops
the parameter count by something like 360× and is the only reason training
fits in a sane amount of CPU time without losing accuracy.

## Why everything is small

- Inputs are 128×128 RGB. Bigger images push every conv kernel through more
  pixels, and the conv loops are already the bottleneck.
- Channels are 8/16/32 (C++) or 16/32/64 (Python). Doubling channels roughly
  quadruples conv cost.
- Single-threaded, no SIMD, no GPU.

Add it all up and a full training run is around an hour. Doubling any of those
numbers would push it past the patience budget I had for this project. If I
ever feel like reopening it I'll redo the math kernels in CUDA. We'll see.

## Dataset

Microsoft "Kaggle Cats and Dogs", roughly 12 500 images per class:
<https://www.microsoft.com/en-us/download/details.aspx?id=54765>

Download, unzip, drop the JPGs into `data/Cats/` and `data/Dogs/`.

## Preprocessing — what `data.cpp` does and why

The raw JPGs come in every shape and size you can imagine — wide cats, tall
dogs, weird crops. The CNN wants every input to be the same fixed size, and
both trainers want a single packed file they can `read()` in one go instead
of decoding ~25 000 JPEGs from disk every epoch. So before training anything,
you run `data.cpp` once. It:

1. Scans `data/Cats/` and `data/Dogs/` for `.jpg` / `.jpeg` files and finds
   the largest dimension across the whole set.
2. For each image: decodes it with `stb_image.h`, letterboxes it onto a
   square canvas of `max_dim × max_dim` (image centred, black padding
   around it — keeps the aspect ratio honest through the resize), then
   box-filter resizes the canvas down to 128×128.
3. Concatenates all the resized bytes for one class into a single binary,
   `mod_data/cats.bin` and `mod_data/dogs.bin`. File format per class is
   `[u32 num_images][u32 size][u32 channels][raw NHWC uint8 bytes ...]`.

Run it once and you can re-train as many times as you want without paying
the JPEG-decode cost again:

```bash
g++ -O2 -std=c++17 data.cpp -o data.exe
./data.exe
```

The output binaries land in `mod_data/` and add up to about 1.2 GB, which is
why they are gitignored. Without them, neither trainer can start.

## Run it end-to-end

From the repo root:

```bash
# 1. Preprocess once. Letterboxes onto a square canvas, then box-filter
#    resizes everything to 128x128 and packs into mod_data/*.bin.
g++ -O2 -std=c++17 data.cpp -o data.exe
./data.exe

# 2a. Train the python version.
python python_version/main.py

# 2b. Or train the c++ version.
g++ -O2 -std=c++17 cpp_version/tensor.cpp cpp_version/data_loader.cpp \
    cpp_version/cnn.cpp cpp_version/main.cpp -o cpp_version/train.exe
./cpp_version/train.exe

# 3. Predict on a new JPG (drop it next to the predict script first).
python python_version/predict.py
# or
g++ -O2 -std=c++17 cpp_version/tensor.cpp cpp_version/cnn.cpp \
    cpp_version/predict.cpp -o cpp_version/predict.exe
./cpp_version/predict.exe
```

## Dependencies

- **Python**: `numpy`, plus `Pillow` only on the predict path (used to decode
  the input JPEG, the same role `stb_image.h` plays on the C++ side).
- **C++**: a C++17 compiler. I built with MSYS2 g++ on Windows; GCC and Clang
  on Linux work too.

That's it. No `requirements.txt` because the list is two items.

## Credits

- [`stb_image.h`](https://github.com/nothings/stb) by Sean Barrett —
  public-domain single-header JPEG decoder, used here so I didn't have to
  write a JPEG decoder from scratch (everything else *is* from scratch).
- Microsoft for the dataset.
- Everything else (data loader, augmentation, conv / pool / matmul / softmax
  forward and backward, training loop, save/load) is hand-written in this repo.
