import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from build_all import build_all, save_all


def _write_method(root, folder, prefix, split_df, n_feat, name_prefix, split):
    d = os.path.join(root, folder)
    os.makedirs(d, exist_ok=True)
    X = np.random.default_rng(0).random((len(split_df), n_feat)).astype(np.float32)
    np.save(os.path.join(d, f"{prefix}_{split}.npy"), X)
    np.save(os.path.join(d, f"labels_{split}.npy"), split_df["label"].to_numpy())
    split_df.to_csv(os.path.join(d, f"rows_{split}.csv"), index=False)
    entries = [{"index": i, "name": f"{name_prefix}{i:03d}", "method": folder} for i in range(n_feat)]
    with open(os.path.join(d, "feature_dictionary.json"), "w") as f:
        json.dump(entries, f)
    return X


@pytest.fixture
def caches(tmp_path):
    splits = tmp_path / "splits"
    splits.mkdir()
    df = pd.DataFrame({"image_name": [f"img_{i}" for i in range(6)], "label": [0, 1, 2, 0, 1, 2]})
    df.to_csv(splits / "train.csv", index=False)
    feats = tmp_path / "features"
    Xt = _write_method(str(feats), "transformer", "transformer", df, 4, "swin_t_", "train")
    Xb = _write_method(str(feats), "bovw", "bovw", df, 3, "bovw_word_", "train")
    return tmp_path, df, Xt, Xb


def test_concatenates_in_order_and_reindexes_dictionary(caches):
    tmp, df, Xt, Xb = caches
    out, d = build_all(str(tmp / "features"), str(tmp / "splits"), ["transformer", "bovw"], ["train"])
    X, y, _ = out["train"]
    assert X.shape == (6, 7)
    assert np.array_equal(X[:, :4], Xt) and np.array_equal(X[:, 4:], Xb)
    assert [e["index"] for e in d] == list(range(7))
    assert d[4]["name"] == "bovw_word_000" and d[4]["method_index"] == 0 and d[4]["source"] == "bovw"
    save_all(out, d, str(tmp / "all"))
    assert np.load(tmp / "all" / "all_train.npy").shape == (6, 7)


def test_rejects_misaligned_rows(caches):
    tmp, df, _, _ = caches
    shuffled = df.iloc[::-1].reset_index(drop=True)
    shuffled.to_csv(tmp / "features" / "bovw" / "rows_train.csv", index=False)
    with pytest.raises(ValueError):
        build_all(str(tmp / "features"), str(tmp / "splits"), ["transformer", "bovw"], ["train"])
