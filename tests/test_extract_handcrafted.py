import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import handcrafted as hc  # noqa: E402
from extract_handcrafted import build_dictionary, describe, extract_one  # noqa: E402
from mrmr_select import feature_group  # noqa: E402


def _img():
    return np.random.default_rng(0).integers(0, 256, (180, 240, 3), dtype=np.uint8)


def test_extract_one_matches_names_and_descriptor_order():
    v, times, t_pre = extract_one(_img())
    names = hc.handcrafted_names(64)
    assert v.shape == (len(names),) == (2330,)
    assert v.dtype == np.float32 and np.all(np.isfinite(v))
    assert set(times) == {"color", "lbp", "glcm", "hog", "pooled_hog"} and t_pre >= 0


def test_dictionary_has_required_fields_for_every_column():
    names = hc.handcrafted_names(64)
    d = build_dictionary(names)
    assert [e["index"] for e in d] == list(range(len(names)))
    for e in d:
        for key in ("index", "name", "method", "descriptor", "calculation", "preprocessing", "resolution"):
            assert key in e
        assert e["resolution"] == [64, 64]


def test_descriptor_ranges_match_readme_and_mrmr_grouping():
    names = hc.handcrafted_names(64)
    groups = [describe(n)[0] for n in names]
    expected = {"Colour": (0, 55), "LBP": (56, 361), "GLCM": (362, 421), "HOG": (422, 2185),
                "Pooled HOG": (2186, 2329)}
    for g, (a, b) in expected.items():
        idx = [i for i, x in enumerate(groups) if x == g]
        assert (idx[0], idx[-1], len(idx)) == (a, b, b - a + 1)
    d = build_dictionary(names)
    assert [feature_group({**e, "source": "handcrafted"}) for e in d] == groups
