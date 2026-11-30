
import numpy as np
import cv2


def uniform_lbp(img, radius=1, neighbors=8):
    """Calculate uniform LBP for each interior pixel."""

    # Convert RGB to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray = gray.astype(np.float64)

    h, w = gray.shape
    pad = int(np.ceil(radius))

    # Coordinates of the center pixels
    y, x = np.mgrid[pad:h-pad, pad:w-pad]

    center = gray[y, x]

    binary_patterns = []

    # Compare every center pixel with its neighbors
    for p in range(neighbors):

        angle = 2 * np.pi * p / neighbors

        nx = x + radius * np.cos(angle)
        ny = y - radius * np.sin(angle)

        # Bilinear interpolation
        x0 = np.floor(nx).astype(int)
        y0 = np.floor(ny).astype(int)

        x1 = np.minimum(x0 + 1, w - 1)
        y1 = np.minimum(y0 + 1, h - 1)

        dx = nx - x0
        dy = ny - y0

        neighbor = (
            gray[y0, x0] * (1-dx) * (1-dy)
            + gray[y0, x1] * dx * (1-dy)
            + gray[y1, x0] * (1-dx) * dy
            + gray[y1, x1] * dx * dy
        )

        binary_patterns.append(
            neighbor >= center - 1e-8
        )

    bits = np.stack(binary_patterns, axis=-1)

    # Count transitions between 0 and 1
    transitions = np.sum(
        bits != np.roll(bits, 1, axis=-1),
        axis=-1
    )

    # Count the number of ones
    ones = np.sum(bits, axis=-1)

    # Uniform patterns: number of ones
    # Non-uniform patterns: neighbors + 1
    lbp = np.where(
        transitions <= 2,
        ones,
        neighbors + 1
    )

    return lbp


def lbp_histogram(lbp, neighbors=8):
    """Calculate a normalized LBP histogram."""

    hist = np.bincount(
        lbp.ravel(),
        minlength=neighbors + 2
    ).astype(np.float32)

    return hist / (hist.sum() + 1e-8)


def lbp_features(img, radius=1, neighbors=8, grid=4):
    """Extract global and spatial LBP histograms."""

    lbp = uniform_lbp(img, radius, neighbors)

    features = []

    # Global histogram
    features.extend(
        lbp_histogram(lbp, neighbors)
    )

    # Divide the LBP image into grid cells
    rows = np.array_split(lbp, grid, axis=0)

    for row in rows:

        cells = np.array_split(row, grid, axis=1)

        for cell in cells:
            features.extend(
                lbp_histogram(cell, neighbors)
            )

    return np.array(features, dtype=np.float32)


def lbp_names(neighbors=8, grid=4):
    """Return one name for every LBP feature."""

    bins = neighbors + 2

    names = [
        f"LBP_global_bin_{b}"
        for b in range(bins)
    ]

    for r in range(grid):
        for c in range(grid):
            for b in range(bins):
                names.append(
                    f"LBP_cell_{r}_{c}_bin_{b}"
                )

    return names


if __name__ == "__main__":

    from data import read_rgb
    from preprocess import preprocess
    import matplotlib.pyplot as plt

    original = read_rgb("Abyssinian_1")

    img = preprocess(original, size=64)

    lbp = uniform_lbp(img)
    features = lbp_features(img)
    names = lbp_names()

    print("Image shape:", img.shape)
    print("LBP image shape:", lbp.shape)
    print("Feature count:", len(features))
    print("Feature type:", features.dtype)

    for name, value in zip(names, features):
        print(f"{name}: {value:.6f}")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(original)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(img)
    axes[1].set_title("Preprocessed Image")
    axes[1].axis("off")

    axes[2].imshow(lbp, cmap="gray", vmin=0, vmax=9)
    axes[2].set_title("Uniform LBP")
    axes[2].axis("off")

    plt.tight_layout()
    plt.show()
