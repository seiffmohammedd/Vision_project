
import numpy as np
import cv2


def channel_statistics(channel):
    """Calculate four statistics for one channel."""

    x = channel.astype(np.float64)

    mean = np.mean(x)
    std = np.std(x)

    if std < 1e-8:
        skewness = 0.0
        kurtosis = 0.0
    else:
        z = (x - mean) / std

        skewness = np.mean(z ** 3)
        kurtosis = np.mean(z ** 4)

    return [mean, std, skewness, kurtosis]


def color_features(img, bins=16):
    """Extract RGB and HSV colour features."""

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

    features = []

    # RGB statistics
    for c in range(3):
        features.extend(
            channel_statistics(img[:, :, c])
        )

    # HSV statistics
    for c in range(3):
        features.extend(
            channel_statistics(hsv[:, :, c])
        )

    # RGB histograms
    for c in range(3):
        hist, _ = np.histogram(
            img[:, :, c],
            bins=bins,
            range=(0, 256)
        )

        hist = hist / hist.sum()
        features.extend(hist)

    # Hue histogram
    hist, _ = np.histogram(
        hsv[:, :, 0],
        bins=bins,
        range=(0, 180)
    )

    hist = hist / hist.sum()
    features.extend(hist)

    return np.array(features, dtype=np.float32)


def color_names(bins=16):
    """Return the name of every feature."""

    names = []

    channels = ["R", "G", "B", "H", "S", "V"]

    statistics = [
        "mean", "std", "skewness", "kurtosis"
    ]

    for channel in channels:
        for stat in statistics:
            names.append(f"{channel}_{stat}")

    for channel in ["R", "G", "B", "H"]:
        for b in range(bins):
            names.append(f"{channel}_hist_{b}")

    return names


# Test on one actual dataset image
if __name__ == "__main__":

    from data import read_rgb
    from preprocess import preprocess

    image = read_rgb("Abyssinian_1")

    image = preprocess(image, size=64)

    features = color_features(image)
    names = color_names()

    print("Image shape:", image.shape)
    print("Feature count:", len(features))
    print("Feature type:", features.dtype)

    for name, value in zip(names, features):
        print(f"{name}: {value:.6f}")
