import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

pytest.importorskip("mrmr")

from mrmr_select import (choose_k, count_by, evaluate_subset, feature_group, method_of, mrmr_info,
                         select_mrmr)


def _toy(seed=0, n=300):
    """4 classes = two independent bits. Column 0 encodes bit 1, column 1 is a near copy of column 0,
    column 2 encodes bit 0 (equally relevant, uncorrelated with column 0), columns 3-7 are noise."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, size=n)
    strong = (y // 2) * 3.0 + rng.normal(0, 0.5, n)
    copy = strong + rng.normal(0, 0.05, n)
    weak = (y % 2) * 3.0 + rng.normal(0, 0.5, n)
    noise = rng.normal(size=(n, 5))
    X = np.column_stack([strong, copy, weak, noise])
    names = ["strong", "copy", "weak"] + [f"noise_{i}" for i in range(5)]
    return X, y, names


def test_first_feature_is_most_relevant_and_redundant_copy_is_penalised():
    X, y, names = _toy()
    cols, seconds = select_mrmr(X, y, names, k=2, n_jobs=1)
    assert seconds >= 0
    assert 2 in cols                  # the two non-redundant signals are chosen ...
    assert not {0, 1} <= set(cols)    # ... never the column and its redundant copy together


def test_selection_deterministic_and_nested():
    X, y, names = _toy(1)
    a, _ = select_mrmr(X, y, names, k=3, n_jobs=1)
    b, _ = select_mrmr(X, y, names, k=3, n_jobs=1)
    c, _ = select_mrmr(X, y, names, k=5, n_jobs=1)
    assert a == b
    assert c[:3] == a
    assert len(set(c)) == 5


def test_selection_ignores_rows_it_is_not_given():
    """Fitting on TRAIN only: changing other rows' labels cannot change the result."""
    X, y, names = _toy(2)
    tr = slice(0, 200)
    a, _ = select_mrmr(X[tr], y[tr], names, k=3, n_jobs=1)
    y2 = y.copy()
    y2[200:] = 0
    b, _ = select_mrmr(X[tr], y2[tr], names, k=3, n_jobs=1)
    assert a == b


def test_constant_feature_never_selected_and_names_checked():
    X, y, names = _toy(3)
    X[:, 5] = 7.0
    cols, _ = select_mrmr(X, y, names, k=7, n_jobs=1)
    assert 5 not in cols
    with pytest.raises(ValueError):
        select_mrmr(X, y, names[:-1] + ["strong"], k=2, n_jobs=1)


def test_evaluate_subset_uses_original_selected_columns():
    X, y, _ = _toy(4)
    good = evaluate_subset(X[:200], y[:200], X[200:], y[200:], [0, 2], 3, "euclidean", 4)
    bad = evaluate_subset(X[:200], y[:200], X[200:], y[200:], [3, 4], 3, "euclidean", 4)
    assert good["acc"] > 0.9 > bad["acc"]
    assert len(good["pred"]) == 100 and 0 <= good["macro_f1"] <= 1


def test_choose_k_prefers_higher_val_then_smaller_k():
    assert choose_k([{"k": 20, "val_acc": .5}, {"k": 50, "val_acc": .6}, {"k": 100, "val_acc": .6}]) == 50


def test_groups_and_methods():
    d = [{"name": "R_mean", "source": "handcrafted"}, {"name": "LBP_global_bin_0"}, {"name": "GLCM_d1_a0_contrast"},
         {"name": "hog_block0_0_cell00_ori0"}, {"name": "pooledhog_region0_0_ori0"}, {"name": "swin_t_000"},
         {"name": "bovw_word_000"}]
    assert [feature_group(e) for e in d] == ["Colour", "LBP", "GLCM", "HOG", "Pooled HOG", "Swin-Tiny", "BoVW"]
    assert count_by(range(7), d, method_of) == {"Handcrafted": 5, "Transformer": 1, "BoVW": 1}


def test_info_reports_ratio():
    info = mrmr_info()
    assert "ratio" in info["combination"] and "F-statistic" in info["relevance"]
