
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data import load_split, read_rgb
from preprocess import preprocess

from handcrafted import extract_feature_sets
from knn import Standardizer, one_nn_predict


FEATURE_SETS = [
    "color",
    "lbp",
    "glcm",
    "hog",
    "pooled_hog"
]


def extract_split(df):

    collected = {
        name: [] for name in FEATURE_SETS
    }

    start = time.perf_counter()

    for i, image_name in enumerate(df.image_name):

        original = read_rgb(image_name)

        img = preprocess(original, size=64)

        features = extract_feature_sets(img)

        for name in FEATURE_SETS:
            collected[name].append(features[name])

        if (i + 1) % 100 == 0:
            print(
                f"Processed {i + 1}/{len(df)} images",
                flush=True
            )

    matrices = {
        name: np.stack(collected[name])
        for name in FEATURE_SETS
    }

    matrices["all_handcrafted"] = np.concatenate(
        [matrices[name] for name in FEATURE_SETS],
        axis=1
    )

    elapsed = time.perf_counter() - start

    print(f"Extraction time: {elapsed:.2f} seconds")

    return matrices


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit", type=int, default=None
    )

    args = parser.parse_args()

    train = load_split("train")
    val = load_split("val")

    if args.limit:

        train = train.sample(
            n=min(args.limit, len(train)),
            random_state=42
        )

        val = val.sample(
            n=min(args.limit, len(val)),
            random_state=42
        )

    y_train = train.label.to_numpy()
    y_val = val.label.to_numpy()

    print("TRAIN images:", len(train))
    print("VAL images:", len(val))
    print("TEST is not used")

    print("\nExtracting TRAIN features...")
    X_train = extract_split(train)

    print("\nExtracting VAL features...")
    X_val = extract_split(val)

    results = []

    print("\nClassification results:")

    for name in X_train:

        # Fit standardization on TRAIN only
        scaler = Standardizer().fit(
            X_train[name]
        )

        train_scaled = scaler.transform(
            X_train[name]
        )

        val_scaled = scaler.transform(
            X_val[name]
        )

        # Use existing teammate's classifier
        predictions = one_nn_predict(
            train_scaled,
            y_train,
            val_scaled
        )

        accuracy = np.mean(
            predictions == y_val
        )

        results.append({
            "feature_set": name,
            "feature_count": X_train[name].shape[1],
            "val_accuracy": accuracy,
            "val_accuracy_percent": accuracy * 100
        })

        print(
            f"{name:20s} "
            f"Features: {X_train[name].shape[1]:5d} "
            f"Accuracy: {accuracy * 100:.2f}%"
        )

    results_df = pd.DataFrame(results)

    output = Path("results/handcrafted_baseline")

    # Keep quick-test results separate
    if args.limit:
        output = output / f"quick_{args.limit}"
    else:
        output = output / "full"

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        output / "baseline_accuracy.csv",
        index=False
    )

    # Generate comparison figure
    plt.figure(figsize=(10, 5))

    bars = plt.bar(
        results_df.feature_set,
        results_df.val_accuracy_percent
    )

    plt.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3
    )

    plt.ylabel("Validation Accuracy (%)")
    plt.title("Handcrafted Features - 1-NN")
    plt.xticks(rotation=20)

    plt.ylim(
        0,
        max(5, results_df.val_accuracy_percent.max() * 1.2)
    )

    plt.tight_layout()

    plt.savefig(
        output / "baseline_accuracy.png",
        dpi=300,
        bbox_inches="tight"
    )

    print("\nResults saved to:", output)

    plt.show()


if __name__ == "__main__":
    main()
