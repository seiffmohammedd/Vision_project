
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import data
import knn
import metrics
import preprocess as pp

from handcrafted import handcrafted_features

# Reuse exactly the same 12 preprocessing
# configurations as the original experiment.

CONFIGS = []

for size in [64, 96]:

    CONFIGS.extend([

        (f"{size}x{size} - no filter",
         dict(size=size)),

        (f"{size}x{size} - mean 3x3",
         dict(size=size, filt="mean", ksize=3)),

        (f"{size}x{size} - mean 5x5",
         dict(size=size, filt="mean", ksize=5)),

        (f"{size}x{size} - gaussian 3x3",
         dict(size=size, filt="gaussian", ksize=3)),

        (f"{size}x{size} - gaussian 5x5",
         dict(size=size, filt="gaussian", ksize=5)),

        (f"{size}x{size} - median 3x3",
         dict(size=size, filt="median", ksize=3)),

        (f"{size}x{size} - median 5x5",
         dict(size=size, filt="median", ksize=5)),

        (f"{size}x{size} - equalisation",
         dict(size=size, contrast="equalize")),

        (f"{size}x{size} - stretching",
         dict(size=size, contrast="stretch")),

        (f"{size}x{size} - normalisation",
         dict(size=size, normalize=True))

    ])



N_CLASSES = 37


def extract(names, cfg):

    features = []
    spent = 0.0

    for i, name in enumerate(names):

        original = data.read_rgb(name)

        start = time.perf_counter()

        img = pp.preprocess(original, **cfg)

        vector = handcrafted_features(img)

        spent += time.perf_counter() - start

        features.append(vector)

        if (i + 1) % 500 == 0:
            print(
                f"  Processed {i+1}/{len(names)}",
                flush=True
            )

    matrix = np.stack(features)

    ms_per_image = spent / len(names) * 1000

    return matrix, ms_per_image


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit", type=int, default=None
    )

    args = parser.parse_args()

    train = data.load_split("train")
    val = data.load_split("val")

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

    print("TRAIN:", len(train))
    print("VAL:", len(val))
    print("TEST is not used")

    output = Path("results/preprocessing_combinations")

    if args.limit:
        output = output / f"quick_{args.limit}"
    else:
        output = output / "full"

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    for index, (name, cfg) in enumerate(CONFIGS):

        print("\n" + "=" * 50)

        print(
            f"Experiment {index+1}/{len(CONFIGS)}:"
            f" {name}",
            flush=True
        )

        start = time.perf_counter()

        # Extract training features
        print("Extracting TRAIN features...")

        X_train, ms_train = extract(
            train.image_name,
            cfg
        )

        # Extract validation features
        print("Extracting VAL features...")

        X_val, ms_val = extract(
            val.image_name,
            cfg
        )

        # Fit standardizer on TRAIN only
        scaler = knn.Standardizer().fit(
            X_train
        )

        train_scaled = scaler.transform(
            X_train
        )

        val_scaled = scaler.transform(
            X_val
        )

        # Use existing 1-NN classifier
        predictions = knn.one_nn_predict(
            train_scaled,
            y_train,
            val_scaled
        )

        accuracy = metrics.accuracy(
            y_val,
            predictions
        )

        macro_f1 = metrics.macro_f1(
            y_val,
            predictions,
            N_CLASSES
        )

        # Weighted average extraction time
        ms_per_image = (
            ms_train * len(train)
            + ms_val * len(val)
        ) / (len(train) + len(val))

        total_time = (
            time.perf_counter() - start
        )

        row = {
            "step": name,
            "val_acc": accuracy,
            "val_accuracy_percent": accuracy * 100,
            "val_macro_f1": macro_f1,
            "n_features": X_train.shape[1],
            "ms_per_image": ms_per_image,
            "total_time_s": total_time
        }

        rows.append(row)

        pd.DataFrame(rows).to_csv(
            output / "table_1_1_all.csv",
            index=False
        )

        print(
            f"VAL Accuracy: {accuracy*100:.2f}%"
        )

        print(
            f"Macro F1: {macro_f1:.4f}"
        )

        print(
            f"Features: {X_train.shape[1]}"
        )

        print(
            f"Extraction: {ms_per_image:.2f} ms/img"
        )

        print(
            f"Total experiment time: {total_time:.2f} s"
        )

    df = pd.DataFrame(rows)

    # Select highest VAL accuracy.
    # In a tie, prefer fewer features,
    # then lower extraction cost.
    best = df.sort_values(
        ["val_acc", "n_features", "ms_per_image"],
        ascending=[False, True, True]
    ).iloc[0]

    print("\n" + "=" * 50)

    print("BEST PREPROCESSING:", best["step"])

    print(
        f"VAL Accuracy: "
        f"{best['val_accuracy_percent']:.2f}%"
    )

    # Plot results
    fig, ax = plt.subplots(
        figsize=(14, 12)
    )

    colors = [
        "seagreen" if step == best["step"]
        else "steelblue"
        for step in df.step
    ]

    bars = ax.barh(
        df.step,
        df.val_accuracy_percent,
        color=colors
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=4
    )

    ax.invert_yaxis()

    ax.set_xlabel("Validation Accuracy (%)")

    ax.set_title(
        "Combined Preprocessing Experiments"
    )

    ax.axvline(
        df.val_accuracy_percent.iloc[0],
        color="black",
        linestyle="--",
        label="64x64 - resize only"
    )

    ax.set_xlim(
        0,
        max(
            5,
            df.val_accuracy_percent.max() * 1.2
        )
    )

    ax.legend()

    plt.tight_layout()

    plt.savefig(
        output / "fig_preprocessing_all.png",
        dpi=300,
        bbox_inches="tight"
    )

    print("\nResults saved to:", output)

    plt.show()


if __name__ == "__main__":
    main()
