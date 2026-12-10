"""Build the ALL feature set: the three Milestone 1 methods concatenated column-wise.

Every method cache lives in its own folder under features/ and follows the convention used by
run_bovw.py / run_transformer_baseline.py:

    features/<method>/<prefix>_{train,val,test}.npy   raw float32 feature matrix (images x features)
    features/<method>/labels_{train,val,test}.npy     labels in the same row order
    features/<method>/rows_{train,val,test}.csv       split rows (image_name, label, ...) in the same order
    features/<method>/feature_dictionary.json         one entry per column (index, name, method, ...)

ALL = handcrafted -> transformer -> BoVW (the order agreed in the README). Before concatenating, the
image names and labels of every method are checked against splits/<split>.csv so that no row can be
misaligned. Raw values are concatenated; nothing is fitted here, so this step cannot leak.

Usage (from the repository root):
    python src/build_all.py                                   # official ALL from all three methods
    python src/build_all.py --methods transformer bovw --splits train val --out features/all_partial
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

# name -> (folder under features/, file prefix of the matrices)
METHODS = {
    "handcrafted": ("handcrafted", "handcrafted"),
    "transformer": ("transformer", "transformer"),
    "bovw": ("bovw", "bovw"),
}
DEFAULT_ORDER = ("handcrafted", "transformer", "bovw")


def load_method_split(feature_root, method, split):
    """Return (X, y, rows DataFrame) of one method cache for one split."""
    folder, prefix = METHODS[method]
    d = os.path.join(feature_root, folder)
    X = np.load(os.path.join(d, f"{prefix}_{split}.npy"))
    y = np.load(os.path.join(d, f"labels_{split}.npy"))
    rows = pd.read_csv(os.path.join(d, f"rows_{split}.csv"))
    if not (len(X) == len(y) == len(rows)):
        raise ValueError(f"{method}/{split}: {len(X)} rows in matrix, {len(y)} labels, {len(rows)} manifest rows")
    return X, y, rows


def load_method_dictionary(feature_root, method):
    folder, _ = METHODS[method]
    with open(os.path.join(feature_root, folder, "feature_dictionary.json"), encoding="utf-8") as f:
        return json.load(f)


def check_alignment(split_df, parts):
    """parts: {method: (X, y, rows)}. Raise if any method's rows/labels differ from the split file."""
    ref_names = split_df["image_name"].to_numpy()
    ref_labels = split_df["label"].to_numpy()
    for method, (X, y, rows) in parts.items():
        if len(rows) != len(ref_names):
            raise ValueError(f"{method}: {len(rows)} rows but the split has {len(ref_names)}")
        if not np.array_equal(rows["image_name"].to_numpy(), ref_names):
            raise ValueError(f"{method}: image order differs from the split file")
        if not np.array_equal(np.asarray(y), ref_labels):
            raise ValueError(f"{method}: labels differ from the split file")


def merge_dictionaries(dicts, methods):
    """Concatenate per-method dictionaries and re-index them to the ALL column order.

    Each entry keeps its original metadata, gains `all_index` == `index` (position in ALL),
    `method_index` (position inside its own method) and `source` (the method key)."""
    merged = []
    for method in methods:
        for local_i, entry in enumerate(dicts[method]):
            e = dict(entry)
            e["method_index"] = local_i
            e["index"] = len(merged)
            e["source"] = method
            e.setdefault("descriptor", e.get("method", method))
            merged.append(e)
    names = [e["name"] for e in merged]
    if len(set(names)) != len(names):
        raise ValueError("feature names are not unique across methods")
    return merged


def build_all(feature_root="features", split_dir="splits", methods=DEFAULT_ORDER, splits=("train", "val", "test")):
    """Return ({split: (X_all, y, rows)}, merged_dictionary)."""
    dicts = {m: load_method_dictionary(feature_root, m) for m in methods}
    out = {}
    for split in splits:
        split_df = pd.read_csv(os.path.join(split_dir, f"{split}.csv"))
        parts = {m: load_method_split(feature_root, m, split) for m in methods}
        check_alignment(split_df, parts)
        for m in methods:
            if parts[m][0].shape[1] != len(dicts[m]):
                raise ValueError(f"{m}: {parts[m][0].shape[1]} columns but {len(dicts[m])} dictionary entries")
        X = np.concatenate([parts[m][0].astype(np.float32) for m in methods], axis=1)
        if not np.all(np.isfinite(X)):
            raise ValueError(f"non-finite values in ALL/{split}")
        out[split] = (X, split_df["label"].to_numpy(), split_df)
    return out, merge_dictionaries(dicts, methods)


def save_all(out, dictionary, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for split, (X, y, rows) in out.items():
        np.save(os.path.join(out_dir, f"all_{split}.npy"), X)
        np.save(os.path.join(out_dir, f"labels_{split}.npy"), y)
        rows.to_csv(os.path.join(out_dir, f"rows_{split}.csv"), index=False)
    with open(os.path.join(out_dir, "feature_dictionary.json"), "w", encoding="utf-8") as f:
        json.dump(dictionary, f, indent=2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", default="features", help="root folder of the method caches")
    p.add_argument("--splits-dir", default="splits")
    p.add_argument("--methods", nargs="+", default=list(DEFAULT_ORDER), choices=list(METHODS))
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    p.add_argument("--out", default="features/all")
    args = p.parse_args()

    out, dictionary = build_all(args.features, args.splits_dir, args.methods, args.splits)
    save_all(out, dictionary, args.out)
    official = list(args.methods) == list(DEFAULT_ORDER) and set(args.splits) == {"train", "val", "test"}
    if official:  # the brief / README ask for the global dictionary at features/feature_dictionary.json
        with open(os.path.join(args.features, "feature_dictionary.json"), "w", encoding="utf-8") as f:
            json.dump(dictionary, f, indent=2)
    for split, (X, _, _) in out.items():
        print(f"ALL/{split}: {X.shape}")
    print(f"methods: {args.methods}; saved to {args.out}" + (" (official ALL)" if official else " (partial ALL, not official)"))


if __name__ == "__main__":
    main()
