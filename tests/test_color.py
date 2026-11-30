
import sys
from pathlib import Path
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

from color import color_features, color_names
from color import channel_statistics


def test_feature_count():
    img = np.zeros((64, 64, 3), dtype=np.uint8)

    features = color_features(img)

    assert len(features) == 88
    assert features.dtype == np.float32


def test_feature_names():
    assert len(color_names()) == 88


def test_constant_channel():
    channel = np.full((64, 64), 100, dtype=np.uint8)

    mean, std, skewness, kurtosis = channel_statistics(channel)

    assert mean == 100
    assert std == 0
    assert skewness == 0
    assert kurtosis == 0


def test_known_statistics():
    channel = np.array([[0, 2], [0, 2]])

    expected = [1, 1, 0, 1]

    assert np.allclose(
        channel_statistics(channel), expected
    )


def test_histogram_normalization():
    img = np.full((64, 64, 3), 100, dtype=np.uint8)

    features = color_features(img)

    for start in range(24, 88, 16):
        hist = features[start:start + 16]

        assert np.isclose(hist.sum(), 1.0)


def test_different_resolutions():
    for size in [64, 96, 128]:
        img = np.zeros((size, size, 3), dtype=np.uint8)

        features = color_features(img)

        assert len(features) == 88
        assert np.all(np.isfinite(features))
