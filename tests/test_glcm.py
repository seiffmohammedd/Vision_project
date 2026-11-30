
import sys
from pathlib import Path
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

from glcm import quantize_image
from glcm import compute_glcm
from glcm import glcm_statistics
from glcm import glcm_features
from glcm import glcm_names


def test_feature_count():
    img = np.zeros((64, 64, 3), dtype=np.uint8)

    features = glcm_features(img)

    assert features.shape == (40,)
    assert features.dtype == np.float32


def test_feature_names():
    assert len(glcm_names()) == 40


def test_quantization():
    img = np.zeros((64, 64, 3), dtype=np.uint8)

    img[:32] = 255

    gray = quantize_image(img, levels=16)

    assert gray.min() == 0
    assert gray.max() == 15


def test_matrix_shape():
    gray = np.zeros((64, 64), dtype=np.int32)

    matrix = compute_glcm(gray)

    assert matrix.shape == (16, 16)


def test_matrix_normalization():
    rng = np.random.default_rng(42)

    gray = rng.integers(0, 16, (64, 64))

    matrix = compute_glcm(gray)

    assert np.isclose(matrix.sum(), 1.0)


def test_matrix_symmetry():
    rng = np.random.default_rng(42)

    gray = rng.integers(0, 16, (64, 64))

    matrix = compute_glcm(gray)

    assert np.allclose(matrix, matrix.T)


def test_constant_image():
    gray = np.full((64, 64), 5, dtype=np.int32)

    matrix = compute_glcm(gray)

    stats = glcm_statistics(matrix)

    expected = [0, 1, 1, 1, 0]

    assert np.allclose(stats, expected)


def test_known_matrix():
    matrix = np.array([
        [0.0, 0.5],
        [0.5, 0.0]
    ])

    expected = [
        1.0,
        0.5,
        np.sqrt(0.5),
        -1.0,
        1.0
    ]

    assert np.allclose(
        glcm_statistics(matrix), expected
    )


def test_known_pixel_pairs():
    gray = np.array([
        [0, 1],
        [0, 1]
    ])

    matrix = compute_glcm(
        gray,
        distance=1,
        angle=0,
        levels=2
    )

    expected = np.array([
        [0.0, 0.5],
        [0.5, 0.0]
    ])

    assert np.allclose(matrix, expected)


def test_different_resolutions():
    for size in [64, 96, 128]:

        img = np.zeros(
            (size, size, 3),
            dtype=np.uint8
        )

        features = glcm_features(img)

        assert len(features) == 40
        assert np.all(np.isfinite(features))
