import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import preprocess as pp  # noqa: E402


def test_kernels_sum_to_one():
    assert abs(pp.mean_kernel(5).sum() - 1) < 1e-6
    g = pp.gaussian_kernel(5)
    assert abs(g.sum() - 1) < 1e-6 and g[2, 2] == g.max()


def test_median_filter_removes_salt_noise():
    img = np.full((9, 9), 50, np.uint8)
    img[4, 4] = 255
    assert np.all(pp.median_filter(img, 3) == 50)
    rgb = np.dstack([img] * 3)
    assert pp.median_filter(rgb, 3).shape == rgb.shape


def test_histogram_counts_every_pixel():
    ch = np.random.default_rng(0).integers(0, 256, (10, 10), dtype=np.uint8)
    h = pp.histogram(ch)
    assert h.shape == (256,) and h.sum() == 100


def test_equalisation_spreads_to_full_range():
    ch = np.tile(np.arange(100, 140, dtype=np.uint8), (10, 1))
    out = pp._equalize_channel(ch)
    assert out.min() == 0 and out.max() == 255


def test_contrast_stretch_and_normalisation():
    ch = np.tile(np.arange(100, 151, dtype=np.uint8), (10, 1))
    s = pp._stretch_channel(ch, 0, 100)
    assert s.min() == 0 and s.max() == 255
    n = pp._normalize_channel(ch, 128, 30)
    assert abs(n.mean() - 128) < 1.5 and abs(n.std() - 30) < 1.5


def test_preprocess_final_configuration_shape():
    img = np.random.default_rng(1).integers(0, 256, (200, 150, 3), dtype=np.uint8)
    out = pp.preprocess(img, size=64, filt="median", ksize=3)
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8
