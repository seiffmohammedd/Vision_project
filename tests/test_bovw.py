import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from bovw import (
    BoVWEncoder,
    build_bovw_feature_dictionary,
    extract_sift_descriptors,
    get_bovw_feature_names,
    subsample_descriptors,
)


def _make_textured_image(seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    for _ in range(40):
        x1, y1 = rng.integers(10, 110, size=2)
        x2, y2 = x1 + int(rng.integers(5, 18)), y1 + int(rng.integers(5, 18))
        color = tuple(int(c) for c in rng.integers(60, 255, size=3))
        img[y1:y2, x1:x2] = color
    return img


def test_sift_extraction_shape_and_dtype():
    img = _make_textured_image(1)
    kps, desc = extract_sift_descriptors(img, image_size=128)
    assert desc.dtype == np.float32
    assert desc.ndim == 2 and desc.shape[1] == 128
    assert len(kps) == len(desc)


def test_zero_keypoints_handled_cleanly():
    blank = np.full((64, 64, 3), 128, dtype=np.uint8)
    kps, desc = extract_sift_descriptors(blank, image_size=64)
    assert len(kps) == 0
    assert desc.shape == (0, 128)


def test_subsample_deterministic_and_capped():
    d1 = np.ones((350, 128), dtype=np.float32)
    d2 = np.full((80, 128), 2.0, dtype=np.float32)
    p1 = subsample_descriptors([d1, d2], max_per_image=200, seed=42)
    p2 = subsample_descriptors([d1, d2], max_per_image=200, seed=42)
    assert p1.shape == (280, 128)
    assert np.array_equal(p1, p2)


def test_bovw_encoder_l1_normalisation_and_empty_image():
    descs = [extract_sift_descriptors(_make_textured_image(i), image_size=128)[1] for i in range(6)]
    enc = BoVWEncoder(vocab_size=16, max_desc_per_image=50, image_size=128, seed=42).fit(descs)

    # Encode textured images + one empty descriptor array
    X = enc.transform(descs + [np.empty((0, 128), dtype=np.float32)])
    assert X.shape == (7, 16)
    assert X.dtype == np.float32
    assert np.all(np.isfinite(X))
    assert np.all(X >= 0.0)

    # Non-empty rows sum to 1.0 (L1 normalised); empty row is all zeros
    for r in range(6):
        if len(descs[r]) > 0:
            assert np.isclose(X[r].sum(), 1.0, atol=1e-5)
    assert np.all(X[6] == 0.0)


def test_feature_names_and_dictionary_schema():
    names = get_bovw_feature_names(100)
    assert len(names) == 100
    assert names[0] == "bovw_word_000"
    assert names[-1] == "bovw_word_099"

    fdict = build_bovw_feature_dictionary(100, image_size=224)
    assert len(fdict) == 100
    required_keys = {"index", "name", "method", "calculation", "preprocessing", "resolution"}
    assert required_keys.issubset(fdict[0].keys())
