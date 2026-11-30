
import sys
from pathlib import Path
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

from handcrafted import (
    extract_feature_sets,
    handcrafted_features,
    handcrafted_names
)


def test_individual_feature_counts():

    img = np.zeros((64, 64, 3), dtype=np.uint8)

    features = extract_feature_sets(img)

    assert len(features["color"]) == 56
    assert len(features["lbp"]) == 306
    assert len(features["glcm"]) == 60
    assert len(features["hog"]) == 1764
    assert len(features["pooled_hog"]) == 144


def test_combined_feature_count():

    img = np.zeros((64, 64, 3), dtype=np.uint8)

    features = handcrafted_features(img)

    assert features.shape == (2330,)
    assert features.dtype == np.float32


def test_feature_names():

    names = handcrafted_names(64)

    assert len(names) == 2330
    assert len(set(names)) == len(names)


def test_finite_values():

    rng = np.random.default_rng(42)

    img = rng.integers(
        0, 256, (64, 64, 3),
        dtype=np.uint8
    )

    features = handcrafted_features(img)

    assert np.all(np.isfinite(features))


def test_different_resolutions():

    expected = {
        64: 2330,
        96: 4922,
        128: 8666
    }

    for size in [64, 96, 128]:

        img = np.zeros(
            (size, size, 3),
            dtype=np.uint8
        )

        features = handcrafted_features(img)
        names = handcrafted_names(size)

        assert len(features) == expected[size]
        assert len(features) == len(names)
        assert np.all(np.isfinite(features))


def test_concatenation_order():

    rng = np.random.default_rng(42)

    img = rng.integers(
        0, 256, (64, 64, 3),
        dtype=np.uint8
    )

    sets = extract_feature_sets(img)

    expected = np.concatenate([
        sets["color"],
        sets["lbp"],
        sets["glcm"],
        sets["hog"],
        sets["pooled_hog"]
    ])

    assert np.allclose(
        handcrafted_features(img),
        expected
    )
