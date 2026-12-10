"""End-to-end check of run_knn_tables.py on tiny synthetic caches (no dataset needed)."""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))


def _make(tmp_path):
    rng = np.random.default_rng(0)
    splits, feats = tmp_path / "splits", tmp_path / "features"
    splits.mkdir()
    sizes = {"train": 74, "val": 37, "test": 37}
    for split, n in sizes.items():
        labels = np.arange(n) % 37
        df = pd.DataFrame({"image_name": [f"{split}_{i}" for i in range(n)], "label": labels,
                           "species": 1, "breed": [f"b{l}" for l in labels]})
        df.to_csv(splits / f"{split}.csv", index=False)
        for folder, d, prefix in (("transformer", 6, "swin_t_"), ("bovw", 4, "bovw_word_")):
            out = feats / folder
            out.mkdir(parents=True, exist_ok=True)
            X = (labels[:, None] * 3.0 + rng.normal(0, 0.2, (n, d))).astype(np.float32)
            np.save(out / f"{folder}_{split}.npy", X)
            np.save(out / f"labels_{split}.npy", labels)
            df.to_csv(out / f"rows_{split}.csv", index=False)
            with open(out / "feature_dictionary.json", "w") as f:
                json.dump([{"index": i, "name": f"{prefix}{i:03d}", "method": folder} for i in range(d)], f)
    return splits, feats


def _run(tmp_path, *extra):
    splits, feats = _make(tmp_path) if not (tmp_path / "splits").exists() else (tmp_path / "splits",
                                                                               tmp_path / "features")
    cmd = [sys.executable, os.path.join(SRC, "run_knn_tables.py"), "--splits-dir", str(splits),
           "--features", str(feats), "--out", str(tmp_path / "out"), *extra]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path)


def test_val_run_writes_grid_and_decisions_without_touching_test(tmp_path):
    r = _run(tmp_path)
    assert r.returncode == 0, r.stderr
    out = tmp_path / "out"
    grid = pd.read_csv(out / "table_1_3_knn_grid_val.csv")
    assert len(grid) == 2 * 8 and grid.groupby("feature_set").chosen.sum().eq(1).all()
    dec = json.load(open(out / "knn_decisions.json"))
    assert dec["test_evaluated"] is False and set(dec["chosen"]) == {"Backbone (Swin-Tiny)", "BoVW"}
    assert not (out / "table_1_2_feature_sets.csv").exists()
    assert (out / "fig_val_acc_vs_k.png").exists()


def test_test_run_uses_frozen_choice(tmp_path):
    assert _run(tmp_path).returncode == 0
    dec_path = tmp_path / "out" / "knn_decisions.json"
    dec = json.load(open(dec_path))
    dec["chosen"]["BoVW"] = {"metric": "cosine", "k": 15, "val_acc": 0.0}     # pretend this was frozen
    json.dump(dec, open(dec_path, "w"))
    r = _run(tmp_path, "--evaluate-test")
    assert r.returncode == 0, r.stderr
    t = pd.read_csv(tmp_path / "out" / "table_1_2_feature_sets.csv").set_index("feature_set")
    assert t.loc["BoVW", "knn_metric"] == "cosine" and t.loc["BoVW", "knn_k"] == 15
    assert {"test_1nn_acc", "test_knn_acc", "test_knn_macro_f1"} <= set(t.columns)


def test_test_run_refuses_without_val_decisions(tmp_path):
    r = _run(tmp_path, "--evaluate-test")
    assert r.returncode != 0
