import time
from pathlib import Path

import numpy as np

from data_loader import augment_batch, iterate_batches, load_dataset
from cnn import CNN


ROOT = Path(__file__).resolve().parent.parent
CATS_BIN = ROOT / "mod_data" / "cats.bin"
DOGS_BIN = ROOT / "mod_data" / "dogs.bin"
MODEL_OUT = Path(__file__).resolve().parent / "model.npz"

BATCH_SIZE = 32
EPOCHS = 15
LR = 1e-2
MOMENTUM = 0.9
TEST_FRAC = 0.2
SEED = 0
PROGRESS_EVERY = 50


def normalize(X_uint8):
    return X_uint8.astype(np.float32) / np.float32(255.0)


def evaluate(model, X, y, batch_size):
    total_loss = 0.0
    total_correct = 0
    total = 0
    for start in range(0, len(X), batch_size):
        X_b = normalize(X[start:start + batch_size])
        y_b = y[start:start + batch_size]
        logits = model.forward(X_b)
        loss, probs = model.loss(logits, y_b)
        preds = probs.argmax(axis=1)
        total_loss += loss * len(X_b)
        total_correct += int((preds == y_b).sum())
        total += len(X_b)
    return total_loss / total, total_correct / total


def save_model(model, path):
    np.savez_compressed(
        path,
        in_shape=np.array(model.in_shape, dtype=np.int64),
        n_classes=np.int64(model.n_classes),
        conv_channels=np.array(model.conv_channels, dtype=np.int64),
        **model.params,
    )


def main():
    print("loading dataset...")
    (X_train, y_train), (X_test, y_test) = load_dataset(
        CATS_BIN, DOGS_BIN, test_frac=TEST_FRAC, seed=SEED,
    )
    print(f"  train: {len(X_train)}   test: {len(X_test)}")
    print(f"  input shape per image: {X_train.shape[1:]}")

    model = CNN(in_shape=tuple(X_train.shape[1:]), n_classes=2, seed=SEED)
    print(f"model parameters: {model.num_params():,}")

    rng = np.random.default_rng(SEED + 1)

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        running_loss = 0.0
        running_correct = 0
        running_seen = 0

        batches = iterate_batches(
            X_train, y_train, BATCH_SIZE, rng,
            shuffle=True, drop_last=False,
        )
        for batch_idx, (X_b, y_b) in enumerate(batches, start=1):
            X_b = augment_batch(X_b, rng)
            X_b = normalize(X_b)

            logits = model.forward(X_b)
            loss, probs = model.loss(logits, y_b)
            model.backward(probs, y_b)
            model.step(LR, MOMENTUM)

            bs = len(X_b)
            running_loss    += loss * bs
            running_correct += int((probs.argmax(axis=1) == y_b).sum())
            running_seen    += bs

            if batch_idx % PROGRESS_EVERY == 0:
                print(f"  epoch {epoch} batch {batch_idx:5d}  "
                      f"loss={running_loss / running_seen:.4f}  "
                      f"acc={running_correct / running_seen:.4f}  "
                      f"elapsed={time.time() - t0:.1f}s")

        train_loss = running_loss / running_seen
        train_acc  = running_correct / running_seen
        print("  evaluating on test set...")
        test_loss, test_acc = evaluate(model, X_test, y_test, BATCH_SIZE)
        dt = time.time() - t0
        print(f"epoch {epoch:2d} done   "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f}   "
              f"test_loss={test_loss:.4f} test_acc={test_acc:.4f}   "
              f"time={dt:.1f}s")

    save_model(model, MODEL_OUT)
    print(f"saved trained model -> {MODEL_OUT}")


if __name__ == "__main__":
    main()
