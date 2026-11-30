
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from data import read_rgb
from preprocess import preprocess
from lbp import uniform_lbp, lbp_histogram


image_names = [
    "Abyssinian_1",
    "beagle_1",
    "samoyed_1"
]

fig, axes = plt.subplots(
    3, 4, figsize=(16, 12)
)

for i, name in enumerate(image_names):

    # Load and preprocess
    original = read_rgb(name)
    img = preprocess(original, size=64)

    # Calculate LBP
    lbp = uniform_lbp(img)

    # Calculate global histogram
    hist = lbp_histogram(lbp)

    # Column 1: Original image
    axes[i, 0].imshow(original)
    axes[i, 0].set_title(name)
    axes[i, 0].axis("off")

    # Column 2: Uniform LBP
    axes[i, 1].imshow(
        lbp,
        cmap="gray",
        vmin=0,
        vmax=9
    )

    axes[i, 1].set_title("Uniform LBP")
    axes[i, 1].axis("off")

    # Column 3: Spatial LBP grid
    axes[i, 2].imshow(
        lbp,
        cmap="gray",
        vmin=0,
        vmax=9
    )

    h, w = lbp.shape

    row_sizes = [
        len(row)
        for row in np.array_split(np.arange(h), 4)
    ]

    col_sizes = [
        len(col)
        for col in np.array_split(np.arange(w), 4)
    ]

    for y in np.cumsum(row_sizes)[:-1]:
        axes[i, 2].axhline(
            y - 0.5,
            color="red",
            linewidth=1.2
        )

    for x in np.cumsum(col_sizes)[:-1]:
        axes[i, 2].axvline(
            x - 0.5,
            color="red",
            linewidth=1.2
        )

    axes[i, 2].set_title("Spatial LBP - 4x4")
    axes[i, 2].axis("off")

    # Column 4: Global histogram
    axes[i, 3].bar(
        np.arange(10),
        hist,
        color="steelblue",
        edgecolor="black"
    )

    axes[i, 3].set_title("Global LBP Histogram")
    axes[i, 3].set_xlabel("LBP Bin")
    axes[i, 3].set_ylabel("Frequency")
    axes[i, 3].set_xticks(range(10))
    axes[i, 3].grid(axis="y", alpha=0.25)

plt.tight_layout(pad=2.5)

# Save figure
Path("results/figures").mkdir(
    parents=True, exist_ok=True
)

plt.savefig(
    "results/figures/lbp_histograms.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
