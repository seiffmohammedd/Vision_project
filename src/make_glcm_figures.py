
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path
from data import read_rgb
from preprocess import preprocess

from glcm import (
    quantize_image,
    compute_glcm,
    glcm_statistics,
    glcm_features,
    glcm_names
)


image_names = [
    "Abyssinian_1",
    "beagle_1",
    "samoyed_1"
]

fig, axes = plt.subplots(
    3, 4, figsize=(18, 13),
    layout="constrained"
)

stat_names = [
    "Contrast",
    "Homogeneity",
    "Energy",
    "Correlation",
    "Entropy"
]

results = []

for i, name in enumerate(image_names):

    # Load and preprocess
    original = read_rgb(name)
    img = preprocess(original, size=64)

    # Quantize grayscale image
    gray = quantize_image(img, levels=16)

    # Calculate one GLCM for visualization
    matrix = compute_glcm(
        gray,
        distance=1,
        angle=0,
        levels=16
    )

    stats = glcm_statistics(matrix)

    # Column 1: Original image
    axes[i, 0].imshow(original)
    axes[i, 0].set_title(name)
    axes[i, 0].axis("off")

    # Column 2: Quantized grayscale
    axes[i, 1].imshow(
        gray,
        cmap="gray",
        vmin=0,
        vmax=15
    )

    axes[i, 1].set_title("Quantized Grayscale")
    axes[i, 1].axis("off")

    # Column 3: GLCM heatmap
    heatmap = axes[i, 2].imshow(
        matrix,
        cmap="viridis",
        vmin=0,
        vmax=1
    )

    axes[i, 2].set_title("GLCM: d=1, angle=0")
    axes[i, 2].set_xlabel("Neighbor intensity")
    axes[i, 2].set_ylabel("Reference intensity")

    fig.colorbar(
        heatmap,
        ax=axes[i, 2],
        fraction=0.046,
        pad=0.04
    )

    # Column 4: Five GLCM statistics
    axes[i, 3].axis("off")

    table_data = [
        [stat, f"{value:.4f}"]
        for stat, value in zip(stat_names, stats)
    ]

    table = axes[i, 3].table(
        cellText=table_data,
        colLabels=["Statistic", "Value"],
        cellLoc="center",
        loc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)

    axes[i, 3].set_title("GLCM Statistics")

    # Store all 40 features in a table
    features = glcm_features(img)
    names = glcm_names()

    row = {"image_name": name}

    row.update(dict(zip(names, features)))

    results.append(row)


# Create output directory
Path("results/figures").mkdir(
    parents=True, exist_ok=True
)

# Save figure
plt.savefig(
    "results/figures/glcm_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

# Save all 40 statistics for every example
pd.DataFrame(results).to_csv(
    "results/glcm_example_statistics.csv",
    index=False
)

plt.show()
