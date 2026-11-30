
import time
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data import load_split, read_rgb
from preprocess import preprocess

from color import color_features
from lbp import lbp_features
from glcm import glcm_features

from knn import Standardizer, one_nn_predict


# ------------------------------------------
# Experimental configurations
# ------------------------------------------

EXPERIMENTS = {

    "color": [
        ("Bins 8", dict(bins=8)),
        ("Bins 16", dict(bins=16)),
        ("Bins 32", dict(bins=32))
    ],

    "lbp": [
        ("Baseline", dict(
            radius=1, neighbors=8, grid=4
        )),
        ("Radius 2", dict(
            radius=2, neighbors=8, grid=4
        )),
        ("Neighbors 16", dict(
            radius=1, neighbors=16, grid=4
        )),
        ("Grid 2x2", dict(
            radius=1, neighbors=8, grid=2
        )),
        ("Grid 8x8", dict(
            radius=1, neighbors=8, grid=8
        ))
    ],

    "glcm": [
        ("Baseline", dict(
            levels=16,
            distances=(1, 2),
            angles=(0, 45, 90, 135)
        )),
        ("Levels 8", dict(
            levels=8,
            distances=(1, 2),
            angles=(0, 45, 90, 135)
        )),
        ("Levels 32", dict(
            levels=32,
            distances=(1, 2),
            angles=(0, 45, 90, 135)
        )),
        ("Distance 1", dict(
            levels=16,
            distances=(1,),
            angles=(0, 45, 90, 135)
        )),
        ("Distances 1,2,3", dict(
            levels=16,
            distances=(1, 2, 3),
            angles=(0, 45, 90, 135)
        )),
        ("Angles 0,90", dict(
            levels=16,
            distances=(1, 2),
            angles=(0, 90)
        ))
    ]
}


EXTRACTORS = {
    "color": color_features,
    "lbp": lbp_features,
    "glcm": glcm_features
}


# ------------------------------------------
# Load and preprocess images once
# ------------------------------------------

def load_images(split):

    df = load_split(split)

    images = []

    for i, name in enumerate(df.image_name):

        original = read_rgb(name)

        img = preprocess(original, size=64)

        images.append(img)

        if (i + 1) % 500 == 0:
            print(
                f"{split}: {i+1}/{len(df)}",
                flush=True
            )

    return np.stack(images), df.label.to_numpy()


# ------------------------------------------
# Extract features for one configuration
# ------------------------------------------

def extract(images, extractor, settings):

    start = time.perf_counter()

    features = np.stack([
        extractor(img, **settings)
        for img in images
    ])

    elapsed = time.perf_counter() - start

    ms_per_image = (
        elapsed / len(images) * 1000
    )

    return features, ms_per_image


# ------------------------------------------
# Main experiment
# ------------------------------------------

def main():

    output = Path("results/handcrafted_tuning")

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Loading TRAIN images...")
    train_images, y_train = load_images("train")

    print("Loading VAL images...")
    val_images, y_val = load_images("val")

    print("TRAIN:", len(train_images))
    print("VAL:", len(val_images))
    print("TEST is not used")

    results = []
    best_settings = {}

    for method, configurations in EXPERIMENTS.items():

        print(f"\n--- {method.upper()} ---")

        extractor = EXTRACTORS[method]

        method_results = []

        for name, settings in configurations:

            X_train, ms_train = extract(
                train_images,
                extractor,
                settings
            )

            X_val, ms_val = extract(
                val_images,
                extractor,
                settings
            )

            # Standardize using TRAIN only
            scaler = Standardizer().fit(X_train)

            X_train_scaled = scaler.transform(
                X_train
            )

            X_val_scaled = scaler.transform(
                X_val
            )

            predictions = one_nn_predict(
                X_train_scaled,
                y_train,
                X_val_scaled
            )

            accuracy = float(
                np.mean(predictions == y_val)
            )

            ms = (
                ms_train * len(train_images)
                + ms_val * len(val_images)
            ) / (
                len(train_images)
                + len(val_images)
            )

            row = {
                "descriptor": method,
                "configuration": name,
                "settings": json.dumps(settings),
                "feature_count": X_train.shape[1],
                "val_accuracy": accuracy,
                "val_accuracy_percent": accuracy * 100,
                "extraction_ms_per_image": ms
            }

            results.append(row)
            method_results.append(row)

            print(
                f"{name:20s} "
                f"Features: {X_train.shape[1]:4d} "
                f"Accuracy: {accuracy*100:.2f}% "
                f"Time: {ms:.3f} ms/img",
                flush=True
            )

            # Save after every experiment
            pd.DataFrame(results).to_csv(
                output / "parameter_tuning.csv",
                index=False
            )

        # Select highest VAL accuracy.
        # If tied, prefer fewer features.
        best = max(
            method_results,
            key=lambda r: (
                r["val_accuracy"],
                -r["feature_count"]
            )
        )

        best_settings[method] = json.loads(
            best["settings"]
        )

        print(
            f"Best {method}: "
            f"{best['configuration']} "
            f"({best['val_accuracy_percent']:.2f}%)"
        )

    # Save chosen settings
    with open(
        output / "best_settings.json",
        "w"
    ) as f:

        json.dump(
            best_settings,
            f,
            indent=4
        )

    # Generate comparison graphs
    df = pd.DataFrame(results)

    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 13),
        layout="constrained"
    )

    for ax, method in zip(
        axes, EXPERIMENTS.keys()
    ):

        subset = df[
            df.descriptor == method
        ]

        bars = ax.bar(
            subset.configuration,
            subset.val_accuracy_percent
        )

        ax.bar_label(
            bars,
            fmt="%.2f%%",
            padding=3
        )

        ax.set_title(
            f"{method.upper()} Parameter Tuning"
        )

        ax.set_ylabel("VAL Accuracy (%)")

        ax.set_ylim(
            0,
            max(
                5,
                subset.val_accuracy_percent.max()
                * 1.2
            )
        )

        ax.grid(axis="y", alpha=0.2)

    plt.savefig(
        output / "parameter_tuning.png",
        dpi=300,
        bbox_inches="tight"
    )

    print("\nBEST SETTINGS:")
    print(json.dumps(best_settings, indent=4))

    print("\nResults saved to:", output)

    plt.show()


if __name__ == "__main__":
    main()
