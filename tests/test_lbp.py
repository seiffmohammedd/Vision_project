
import sys
from pathlib import Path
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

from lbp import uniform_lbp
from lbp import lbp_histogram
from lbp import lbp_features
from lbp import lbp_names


def test_feature_count():
    img = np.zeros((64, 64, 3), dtype=np.uint8)

    features = lbp_features(img)

    assert features.shape == (170,)
    assert features.dtype == np.float32


def test_feature_names():
    assert len(lbp_names()) == 170


def test_lbp_image_shape():
    img = np.zeros((64, 64, 3), dtype=np.uint8)

    result = uniform_lbp(img)

    assert result.shape == (62, 62)


def test_constant_image():
    img = np.full((64, 64, 3), 100, dtype=np.uint8)

    result = uniform_lbp(img)

    # All neighbors equal the center.
    # All eight comparisons should be 1.
    assert np.all(result == 8)


def test_histogram():
    patterns = np.array([
        [0, 1],
        [1, 8]
    ])

    hist = lbp_histogram(patterns)

    expected = np.array([
        0.25, 0.50, 0, 0, 0,
        0, 0, 0, 0.25, 0
    ])

    assert np.allclose(hist, expected)


def test_histogram_normalization():
    rng = np.random.default_rng(42)

    img = rng.integers(
        0, 256, (64, 64, 3),
        dtype=np.uint8
    )

    features = lbp_features(img)

    histograms = features.reshape(17, 10)

    assert np.allclose(
        histograms.sum(axis=1), 1.0
    )


def test_valid_lbp_range():
    rng = np.random.default_rng(42)

    img = rng.integers(
        0, 256, (64, 64, 3),
        dtype=np.uint8
    )

    result = uniform_lbp(img)

    assert result.min() >= 0
    assert result.max() <= 9


def test_different_resolutions():
    for size in [64, 96, 128]:

        img = np.zeros(
            (size, size, 3),
            dtype=np.uint8
        )

        features = lbp_features(img)

        assert len(features) == 170
        assert np.all(np.isfinite(features))


def test_bright_center():
    img = np.zeros((3, 3, 3), dtype=np.uint8)

    img[1, 1] = 255

    result = uniform_lbp(img)

    # All neighbors are darker than the center.
    assert result[0, 0] == 0
