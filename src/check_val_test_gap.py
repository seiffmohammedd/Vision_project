"""Why VAL accuracy is higher than TEST accuracy: neighbouring image numbers in TRAIN.

Image names are <breed>_<number>. The brief's TRAIN/VAL split comes from the official trainval list, so
almost every VAL image has a TRAIN image of the same breed with an adjacent number (often the same pet or
photo series), while the official TEST images mostly come from separate number ranges. This script
measures that and how many correct 1-NN predictions are such "adjacent-number" matches.
It only analyses predictions after TEST was evaluated; nothing here changes any choice.

Usage (repository root):  python src/check_val_test_gap.py   -> results/val_test_gap_analysis.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import knn  # noqa: E402
from run_knn_tables import cache_available, load_set  # noqa: E402
from m1_config import FEATURE_SETS  # noqa: E402

GAP = 3


def parse(df):
    p = df.image_name.str.rsplit("_", n=1)
    return p.str[0].to_numpy(), p.str[1].astype(int).to_numpy()


def main():
    tr = pd.read_csv("splits/train.csv")
    tb, tn = parse(tr)
    rows = []
    for split in ("val", "test"):
        q = pd.read_csv(f"splits/{split}.csv")
        qb, qn = parse(q)
        min_gap = np.array([np.min(np.abs(tn[tb == b] - n)) for b, n in zip(qb, qn)])
        for fs in ("All handcrafted", "Backbone (Swin-Tiny)", "BoVW", "ALL"):
            if not cache_available(FEATURE_SETS[fs][0], ["train", split]):
                continue
            Xtr, ytr = load_set(fs, "train")
            Xq, yq = load_set(fs, split)
            sc = knn.Standardizer().fit(Xtr)
            nn = knn.distance_matrix(sc.transform(Xq), sc.transform(Xtr)).argmin(axis=1)
            correct = ytr[nn] == yq
            adjacent = correct & (np.abs(qn - tn[nn]) <= GAP)
            rows.append({"split": split, "feature_set": fs,
                         "share_with_same_breed_train_id_within_3": float(np.mean(min_gap <= GAP)),
                         "median_min_id_gap": float(np.median(min_gap)),
                         "1nn_acc": float(correct.mean()),
                         "1nn_correct_via_adjacent_id": float(adjacent.mean()),
                         "share_of_correct_via_adjacent_id": float(adjacent.sum() / max(correct.sum(), 1)),
                         "1nn_acc_without_adjacent_matches": float((correct & ~adjacent).mean())})
    out = pd.DataFrame(rows)
    out.to_csv("results/val_test_gap_analysis.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
