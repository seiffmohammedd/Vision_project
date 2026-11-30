
import argparse
import json
import time
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torchvision

import data
import knn
import metrics

from transformer import (
    load_transformer,
    transformer_features,
    transformer_names,
    FEATURE_DIM,
    IMAGE_SIZE,
    DEVICE
)


def extract_split(df, model, split_name):

    features = np.empty(
        (len(df), FEATURE_DIM),
        dtype=np.float32
    )

    extraction_time = 0.0

    print(f"\nExtracting {split_name.upper()} features...")

    for i, image_name in enumerate(df["image_name"]):

        img = data.read_rgb(image_name)

        start = time.perf_counter()

        vector = transformer_features(img, model)

        elapsed = time.perf_counter() - start

        extraction_time += elapsed

        assert vector.shape == (FEATURE_DIM,)
        assert np.isfinite(vector).all()

        features[i] = vector

        if (i + 1) % 100 == 0 or i + 1 == len(df):

            print(
                f"{split_name.upper()}: "
                f"{i + 1}/{len(df)} images"
            )

    ms_per_image = (
        extraction_time / len(df)
    ) * 1000

    print("Matrix shape:", features.shape)

    print(
        f"Average extraction time: "
        f"{ms_per_image:.2f} ms/image"
    )

    return features, extraction_time


def save_split(df, features, split_name, output):

    np.save(
        output / f"transformer_{split_name}.npy",
        features
    )

    np.save(
        output / f"labels_{split_name}.npy",
        df["label"].to_numpy()
    )

    df.to_csv(
        output / f"rows_{split_name}.csv",
        index=False
    )


def save_feature_dictionary(output):

    dictionary = []

    for i, name in enumerate(transformer_names()):

        dictionary.append({

            "index": i,

            "name": name,

            "method": "Frozen Transformer",

            "descriptor": "Swin-Tiny",

            "calculation": (
                f"Learned activation {i} from the "
                "global average pooled Swin-Tiny "
                "backbone before classification."
            ),

            "preprocessing": (
                "RGB, bicubic resizing, "
                "ImageNet normalisation"
            ),

            "resolution": [224, 224],

            "weights": "IMAGENET1K_V1"

        })

    with open(
        output / "feature_dictionary.json",
        "w"
    ) as f:

        json.dump(dictionary, f, indent=4)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    train = data.load_split("train")
    val = data.load_split("val")

    if args.limit:

        train = train.sample(
            n=min(args.limit, len(train)),
            random_state=42
        ).reset_index(drop=True)

        val = val.sample(
            n=min(args.limit, len(val)),
            random_state=42
        ).reset_index(drop=True)

        output = (
            Path("results/transformer")
            / f"quick_{args.limit}"
        )

    else:

        output = Path("features/transformer")

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Device:", DEVICE)
    print("TRAIN:", len(train))
    print("VAL:", len(val))
    print("TEST is not used")

    # Load the network once

    print("\nLoading Swin-Tiny...")

    model = load_transformer()

    # Warm up the network before timing

    warmup_img = data.read_rgb(
        train.iloc[0]["image_name"]
    )

    transformer_features(warmup_img, model)

    # Extract TRAIN features

    X_train, train_time = extract_split(
        train, model, "train"
    )

    # Extract VAL features

    X_val, val_time = extract_split(
        val, model, "val"
    )

    y_train = train["label"].to_numpy()
    y_val = val["label"].to_numpy()

    # Save original feature values

    save_split(
        train, X_train, "train", output
    )

    save_split(
        val, X_val, "val", output
    )

    # Standardise using TRAIN only

    scaler = knn.Standardizer()

    scaler.fit(X_train)

    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # 1-NN classification

    print("\nRunning 1-NN classification...")

    predictions = knn.one_nn_predict(
        X_train_scaled,
        y_train,
        X_val_scaled
    )

    # Evaluation

    accuracy = metrics.accuracy(
        y_val, predictions
    )

    macro_f1 = metrics.macro_f1(
        y_val, predictions, 37
    )

    total_images = len(train) + len(val)

    avg_time = (
        (train_time + val_time)
        / total_images
    ) * 1000

    print("\n========== FINAL RESULTS ==========")

    print("Method: Frozen Swin-Tiny")

    print("TRAIN shape:", X_train.shape)
    print("VAL shape:", X_val.shape)

    print(f"VAL Accuracy: {accuracy * 100:.2f}%")

    print(f"VAL Macro-F1: {macro_f1:.4f}")

    print(f"Features: {FEATURE_DIM}")

    print(f"Time per image: {avg_time:.2f} ms")

    # Save results

    results = pd.DataFrame([{

        "method": "Swin-Tiny",

        "val_acc": accuracy,

        "val_accuracy_percent": accuracy * 100,

        "val_macro_f1": macro_f1,

        "n_features": FEATURE_DIM,

        "ms_per_image": avg_time,

        "train_extraction_s": train_time,

        "val_extraction_s": val_time

    }])

    results.to_csv(
        output / "transformer_baseline.csv",
        index=False
    )

    # Save validation predictions

    prediction_table = val.copy()

    prediction_table["predicted_label"] = predictions

    prediction_table["correct"] = (
        y_val == predictions
    )

    prediction_table.to_csv(
        output / "val_predictions.csv",
        index=False
    )

    # Save feature dictionary

    save_feature_dictionary(output)

    # Save hardware and model information

    hardware = {

        "device": str(DEVICE),

        "processor": platform.processor(),

        "platform": platform.platform(),

        "torch_version": torch.__version__,

        "torchvision_version": torchvision.__version__,

        "model": "Swin-Tiny",

        "weights": "IMAGENET1K_V1",

        "image_size": IMAGE_SIZE,

        "feature_count": FEATURE_DIM,

        "frozen": True,

        "batch_size": 1,

        "timing": (
            "Preprocessing and feature extraction; "
            "excludes image loading and model loading."
        )

    }

    with open(
        output / "hardware.json",
        "w"
    ) as f:

        json.dump(hardware, f, indent=4)

    # Compare both methods
    # Only use full results for the comparison

    if args.limit is None:

        methods = [
            "Handcrafted",
            "Frozen Swin-Tiny"
        ]

        accuracies = [
            12.36,
            accuracy * 100
        ]

        fig, ax = plt.subplots(figsize=(8, 5))

        bars = ax.bar(
            methods,
            accuracies,
            color=["steelblue", "seagreen"]
        )

        ax.bar_label(
            bars,
            fmt="%.2f%%",
            padding=4
        )

        ax.set_ylabel("Validation Accuracy (%)")

        ax.set_title(
            "Handcrafted vs Transformer Features"
        )

        ax.set_ylim(0, 105)

        ax.grid(
            axis="y",
            alpha=0.25
        )

        plt.tight_layout()

        plt.savefig(
            output / "method_comparison.png",
            dpi=300
        )

        plt.show()

    print("\nResults saved to:", output)


if __name__ == "__main__":
    main()
