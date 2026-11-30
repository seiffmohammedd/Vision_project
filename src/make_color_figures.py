
import numpy as np
import cv2
import matplotlib.pyplot as plt

from pathlib import Path
from data import read_rgb
from preprocess import preprocess

# Choose three different breeds
image_names = [
    "Abyssinian_1",
    "beagle_1",
    "samoyed_1"
]

fig, axes = plt.subplots(3, 3, figsize=(15, 12))

for i, name in enumerate(image_names):

    # Load and preprocess the image
    original = read_rgb(name)
    img = preprocess(original, size=64)

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

    # Display the original image
    axes[i, 0].imshow(original)
    axes[i, 0].set_title(name)
    axes[i, 0].axis("off")

    # RGB histograms
    for c, color in enumerate(["red", "green", "blue"]):

        hist, edges = np.histogram(
            img[:, :, c],
            bins=16,
            range=(0, 256)
        )

        hist = hist / hist.sum()

        axes[i, 1].stairs(
            hist, edges,
            color=color,
            label=color
        )

    axes[i, 1].set_title("RGB Histogram")
    axes[i, 1].set_xlabel("Intensity")
    axes[i, 1].set_ylabel("Frequency")
    axes[i, 1].legend()

    # Hue histogram
    hist, edges = np.histogram(
        hsv[:, :, 0],
        bins=16,
        range=(0, 180)
    )

    hist = hist / hist.sum()

    axes[i, 2].stairs(
        hist, edges,
        color="purple",
        fill=True,
        alpha=0.6
    )

    axes[i, 2].set_title("Hue Histogram")
    axes[i, 2].set_xlabel("Hue")
    axes[i, 2].set_ylabel("Frequency")

plt.tight_layout(pad=2.5)

# Save the figure for the report
Path("results/figures").mkdir(
    parents=True, exist_ok=True
)

plt.savefig(
    "results/figures/color_histograms.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
