
import numpy as np
import cv2


def quantize_image(img, levels=16):
    """Convert RGB to grayscale and reduce grey levels."""

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    quantized = (
        gray.astype(np.int32) * levels // 256
    )

    return quantized


def compute_glcm(gray, distance=1, angle=0, levels=16):
    """Calculate a symmetric normalized GLCM."""

    offsets = {
        0:   (0, 1),
        45:  (-1, 1),
        90:  (-1, 0),
        135: (-1, -1)
    }

    dy, dx = offsets[angle]

    dy *= distance
    dx *= distance

    h, w = gray.shape

    # Select valid reference pixels
    y_start = max(0, -dy)
    y_end = min(h, h - dy)

    x_start = max(0, -dx)
    x_end = min(w, w - dx)

    first = gray[
        y_start:y_end,
        x_start:x_end
    ]

    # Select corresponding neighboring pixels
    second = gray[
        y_start + dy:y_end + dy,
        x_start + dx:x_end + dx
    ]

    # Encode intensity pairs
    indices = (
        first.ravel() * levels
        + second.ravel()
    )

    # Count intensity pairs
    matrix = np.bincount(
        indices,
        minlength=levels * levels
    ).reshape(levels, levels)

    # Make the matrix symmetric
    matrix = matrix + matrix.T

    matrix = matrix.astype(np.float64)

    # Normalize
    total = matrix.sum()

    if total > 0:
        matrix /= total

    return matrix


def glcm_statistics(matrix):
    """Calculate the five required GLCM statistics."""

    levels = matrix.shape[0]

    i, j = np.indices((levels, levels))

    # 1. Contrast
    contrast = np.sum(
        (i - j) ** 2 * matrix
    )

    # 2. Homogeneity
    homogeneity = np.sum(
        matrix / (1 + (i - j) ** 2)
    )

    # 3. Energy
    energy = np.sqrt(
        np.sum(matrix ** 2)
    )

    # 4. Correlation
    mean_i = np.sum(i * matrix)
    mean_j = np.sum(j * matrix)

    std_i = np.sqrt(
        np.sum((i - mean_i) ** 2 * matrix)
    )

    std_j = np.sqrt(
        np.sum((j - mean_j) ** 2 * matrix)
    )

    if std_i * std_j < 1e-8:
        correlation = 1.0
    else:
        correlation = np.sum(
            (i - mean_i)
            * (j - mean_j)
            * matrix
        ) / (std_i * std_j)

    # 5. Entropy
    nonzero = matrix[matrix > 0]

    entropy = -np.sum(
        nonzero * np.log2(nonzero)
    )

    return [
        contrast,
        homogeneity,
        energy,
        correlation,
        entropy
    ]


def glcm_features(
    img,
    levels=16,
    distances=(1, 2),
    angles=(0, 45, 90, 135)
):
    """Extract GLCM features for all settings."""

    gray = quantize_image(img, levels)

    features = []

    for distance in distances:

        for angle in angles:

            matrix = compute_glcm(
                gray,
                distance,
                angle,
                levels
            )

            features.extend(
                glcm_statistics(matrix)
            )

    return np.array(features, dtype=np.float32)


def glcm_names(
    distances=(1, 2),
    angles=(0, 45, 90, 135)
):
    """Return the name of every GLCM feature."""

    names = []

    statistics = [
        "contrast",
        "homogeneity",
        "energy",
        "correlation",
        "entropy"
    ]

    for distance in distances:

        for angle in angles:

            for stat in statistics:

                names.append(
                    f"GLCM_d{distance}_a{angle}_{stat}"
                )

    return names


if __name__ == "__main__":

    from data import read_rgb
    from preprocess import preprocess
    import matplotlib.pyplot as plt

    original = read_rgb("Abyssinian_1")

    img = preprocess(original, size=64)

    gray = quantize_image(img)

    matrix = compute_glcm(
        gray,
        distance=1,
        angle=0
    )

    features = glcm_features(img)
    names = glcm_names()

    print("Image shape:", img.shape)
    print("GLCM shape:", matrix.shape)
    print("GLCM sum:", matrix.sum())
    print("Feature count:", len(features))
    print("Feature type:", features.dtype)

    for name, value in zip(names, features):
        print(f"{name}: {value:.6f}")

    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4)
    )

    axes[0].imshow(original)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(
        gray,
        cmap="gray",
        vmin=0,
        vmax=15
    )

    axes[1].set_title("Quantized Grayscale")
    axes[1].axis("off")

    heatmap = axes[2].imshow(
        matrix,
        cmap="viridis"
    )

    axes[2].set_title("GLCM: d=1, angle=0")
    axes[2].set_xlabel("Neighbor intensity")
    axes[2].set_ylabel("Reference intensity")

    fig.colorbar(heatmap, ax=axes[2])

    plt.tight_layout()
    plt.show()
