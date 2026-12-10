import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from hog import cell_histograms, hog, hog_length, hog_names, pooled_hog, pooled_hog_names  # noqa: E402


def _img(size=64, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8)


def test_hog_dimensions_match_names_at_every_resolution():
    for size in (64, 96, 128):
        v = hog(_img(size))
        assert v.shape == (hog_length(size),) == (len(hog_names(size)),)
        assert v.dtype == np.float32 and np.all(np.isfinite(v))
    assert hog_length(64) == 1764


def test_hog_blocks_are_l2hys_normalised():
    v = hog(_img()).reshape(-1, 36)
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-3)


def test_vertical_edge_votes_in_horizontal_gradient_bin():
    img = np.zeros((16, 16), np.uint8)
    img[:, 8:] = 255
    h = cell_histograms(img, cell=8, nbins=9)
    assert h[..., 0].sum() > 0 and np.allclose(h[..., 1:], 0)   # gradient along x -> 0 deg bin


def test_constant_image_gives_zero_hog_and_pooled_hog():
    img = np.full((64, 64, 3), 100, np.uint8)
    assert np.allclose(hog(img), 0)
    assert np.allclose(pooled_hog(img), 0)


def test_pooled_hog_shape_and_names():
    v = pooled_hog(_img())
    assert v.shape == (144,) == (len(pooled_hog_names()),)
