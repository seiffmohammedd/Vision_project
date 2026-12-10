"""Table 1.4 - mRMR feature selection on ALL (and the mRMR rows of the cost table 1.5).

Protocol (brief, Milestone 1 section 6 and Table 1.4):
  1. Load the ALL cache built by src/build_all.py (raw values, rows checked against splits/).
  2. K-NN setting: the one chosen for ALL in Table 1.3. Pass it with --knn-k/--knn-metric. If it is not given,
     the Table 1.3 grid (K in {3,5,9,15} x {euclidean, cosine}) is run on VAL for the full ALL set, with the
     same tie-break as knn.grid_search, and saved, so the setting is still chosen on VAL only.
  3. For every k in {20, 50, 100}: fit mrmr_classif on TRAIN features + TRAIN labels only, keep the ORIGINAL
     values of the selected columns, standardise them with TRAIN statistics, and score K-NN on VAL.
  4. Choose k on VAL (highest accuracy, ties -> smaller k) and write that decision to disk.
  5. Only with --evaluate-test, and only after step 4 is saved: score each k once on TEST. Nothing is chosen
     from TEST.

Usage (repository root):
    python src/build_all.py
    python src/run_mrmr.py                                       # VAL only; k chosen and frozen
    python src/run_mrmr.py --knn-k 9 --knn-metric cosine         # use the Table 1.3 choice for ALL
    python src/run_mrmr.py --knn-k 9 --knn-metric cosine --evaluate-test   # final TEST run, once
"""
import argparse
import json
import os
import platform
import time

import numpy as np
import pandas as pd

from knn import Standardizer, grid_search
from metrics import confusion_matrix
from mrmr_select import (choose_k, count_by, evaluate_subset, feature_group, method_of, mrmr_info,
                         relevance_scores, select_mrmr)

GROUP_ORDER = ["Colour", "LBP", "GLCM", "HOG", "Pooled HOG", "Swin-Tiny", "BoVW"]
METHOD_ORDER = ["Handcrafted", "Transformer", "BoVW"]


def load_all(all_dir, split, split_dir="splits"):
    X = np.load(os.path.join(all_dir, f"all_{split}.npy"))
    y = np.load(os.path.join(all_dir, f"labels_{split}.npy"))
    rows = pd.read_csv(os.path.join(all_dir, f"rows_{split}.csv"))
    ref = pd.read_csv(os.path.join(split_dir, f"{split}.csv"))
    if not (np.array_equal(rows["image_name"].to_numpy(), ref["image_name"].to_numpy())
            and np.array_equal(y, ref["label"].to_numpy())):
        raise ValueError(f"ALL/{split} rows or labels do not match {split_dir}/{split}.csv")
    return X, y, rows


def hardware_info():
    info = {"python": platform.python_version(), "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
            "numpy": np.__version__, "pandas": pd.__version__}
    try:
        import sklearn
        info["sklearn"] = sklearn.__version__
    except ImportError:
        pass
    return info


def plot_val_vs_k(rows, full_acc, chosen_k, setting, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks = [r["k"] for r in rows]
    acc = [100 * r["val_acc"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(ks, acc, color="#257de0", lw=2, marker="o", ms=8, label="mRMR-selected ALL")
    for k, a in zip(ks, acc):
        ax.annotate(f"{a:.1f}%", (k, a), textcoords="offset points", xytext=(0, 10), ha="center",
                    fontsize=9, color="#191919", fontweight="bold" if k == chosen_k else "normal")
    if full_acc is not None:
        ax.axhline(100 * full_acc, color="#666666", lw=1, ls="--")
        ax.annotate(f"ALL, no selection ({100 * full_acc:.1f}%)", (ks[-1], 100 * full_acc), xytext=(0, -12),
                    textcoords="offset points", ha="right", fontsize=8, color="#666666")
    ax.set_xticks(ks)
    ax.set_xlabel("Number of selected features k")
    ax.set_ylabel("VAL accuracy (%)")
    ax.set_title(f"VAL accuracy vs mRMR k (K-NN: K={setting['k']}, {setting['metric']})", fontsize=10)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_per_group(per_group, ks, path, present_groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = [g for g in GROUP_ORDER if g in present_groups]  # show 0 for descriptors never selected
    colors = ["#257de0", "#f47230", "#00b894"]
    x = np.arange(len(groups))
    w = 0.8 / len(ks)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, k in enumerate(ks):
        vals = [per_group[k].get(g, 0) for g in groups]
        bars = ax.bar(x + (i - (len(ks) - 1) / 2) * w, vals, w * 0.92, color=colors[i % 3], label=f"k={k}")
        ax.bar_label(bars, fontsize=7, color="#191919")
    ax.set_xticks(x, groups, fontsize=9)
    ax.set_ylabel("Selected features")
    ax.set_title("mRMR-selected features per descriptor", fontsize=10)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--all-dir", default="features/all")
    p.add_argument("--splits-dir", default="splits")
    p.add_argument("--out", default="results/mrmr")
    p.add_argument("--ks", type=int, nargs="+", default=[20, 50, 100], help="numbers of features to try")
    p.add_argument("--knn-k", type=int, default=None, help="K chosen for ALL in Table 1.3")
    p.add_argument("--knn-metric", choices=["euclidean", "cosine"], default=None)
    p.add_argument("--evaluate-test", action="store_true", help="final TEST run (once, after k is frozen)")
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--limit", type=int, default=None, help="smoke test: first N rows of each split")
    args = p.parse_args()
    if (args.knn_k is None) != (args.knn_metric is None):
        p.error("give both --knn-k and --knn-metric, or neither")
    os.makedirs(args.out, exist_ok=True)

    with open(os.path.join(args.all_dir, "feature_dictionary.json"), encoding="utf-8") as f:
        dictionary = json.load(f)
    names = [e["name"] for e in dictionary]
    Xtr, ytr, _ = load_all(args.all_dir, "train", args.splits_dir)
    Xva, yva, _ = load_all(args.all_dir, "val", args.splits_dir)
    if args.limit:
        Xtr, ytr, Xva, yva = Xtr[:args.limit], ytr[:args.limit], Xva[:args.limit], yva[:args.limit]
    if Xtr.shape[1] != len(dictionary):
        raise ValueError("ALL matrix and dictionary have different column counts")
    n_classes = int(max(ytr.max(), yva.max())) + 1
    all_cols = np.arange(Xtr.shape[1])
    print(f"ALL: TRAIN {Xtr.shape}, VAL {Xva.shape}; methods {count_by(all_cols, dictionary, method_of)}")

    # --- K-NN setting for ALL (Table 1.3) -------------------------------------------------------------
    if args.knn_k is not None:
        setting = {"k": args.knn_k, "metric": args.knn_metric, "source": "given (Table 1.3 choice for ALL)"}
    else:
        sc = Standardizer().fit(Xtr)
        grid_rows, best = grid_search(sc.transform(Xtr), ytr, sc.transform(Xva), yva, n_classes=n_classes)
        pd.DataFrame(grid_rows).to_csv(os.path.join(args.out, "all_knn_grid_val.csv"), index=False)
        setting = {"k": best["k"], "metric": best["metric"],
                   "source": "Table 1.3 grid on VAL for the full ALL set (all_knn_grid_val.csv)"}
    print(f"K-NN setting: K={setting['k']}, {setting['metric']} ({setting['source']})")

    full_val = evaluate_subset(Xtr, ytr, Xva, yva, all_cols, setting["k"], setting["metric"], n_classes)
    relevance = relevance_scores(Xtr, ytr)

    # --- mRMR on TRAIN for every k, scored on VAL -----------------------------------------------------
    rows, selections, per_method, per_group = [], {}, {}, {}
    for k in args.ks:
        cols, sel_s = select_mrmr(Xtr, ytr, names, k, n_jobs=args.n_jobs)
        selections[k] = cols
        r = evaluate_subset(Xtr, ytr, Xva, yva, cols, setting["k"], setting["metric"], n_classes)
        per_method[k] = count_by(cols, dictionary, method_of)
        per_group[k] = count_by(cols, dictionary, feature_group)
        rows.append({"k": k, "n_selected": len(cols), "val_acc": r["acc"], "val_macro_f1": r["macro_f1"],
                     "selection_time_s": sel_s, "val_pred_ms_per_image": r["pred_ms_per_image"],
                     **{f"n_{m.lower()}": per_method[k].get(m, 0) for m in METHOD_ORDER},
                     **{f"n_{g.lower().replace(' ', '_').replace('-', '_')}": per_group[k].get(g, 0)
                        for g in GROUP_ORDER}})
        print(f"k={k:3d}: VAL acc {100 * r['acc']:.2f}%  macro-F1 {r['macro_f1']:.4f}  "
              f"selection {sel_s:.1f}s  per method {per_method[k]}")
        pd.DataFrame([{"rank": i + 1, "all_index": int(c), "name": names[c], "method": method_of(dictionary[c]),
                       "descriptor": feature_group(dictionary[c]), "train_f_relevance": float(relevance[c])}
                      for i, c in enumerate(cols)]).to_csv(os.path.join(args.out, f"selected_features_k{k}.csv"),
                                                          index=False)

    # mRMR is greedy and deterministic, so a smaller k must be a prefix of a larger k; check it
    ks_sorted = sorted(args.ks)
    nested = all(selections[a] == selections[b][:len(selections[a])] for a, b in zip(ks_sorted, ks_sorted[1:]))

    chosen = choose_k(rows)
    print(f"Chosen on VAL: k={chosen}")
    meta = {
        "mrmr": mrmr_info(),
        "knn_setting": setting,
        "ks_tried": args.ks,
        "chosen_k": chosen,
        "choice_rule": "highest VAL accuracy with the Table 1.3 K-NN setting for ALL; ties -> smaller k",
        "selections_are_nested": nested,
        "selected_all_indices": {str(k): [int(c) for c in selections[k]] for k in args.ks},
        "all_shape_train": list(Xtr.shape), "all_shape_val": list(Xva.shape),
        "all_features_per_method": count_by(all_cols, dictionary, method_of),
        "full_all_val_acc": full_val["acc"], "full_all_val_macro_f1": full_val["macro_f1"],
        "standardisation": "knn.Standardizer fitted on the TRAIN rows of the selected columns only",
        "limit": args.limit,
        "test_evaluated": False,
        "hardware": hardware_info(),
        "timing": "selection_time_s = wall time of mrmr_classif on TRAIN (n_jobs=%d); prediction time excludes "
                  "standardisation and I/O" % args.n_jobs,
    }
    meta_path = os.path.join(args.out, "mrmr_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:   # decision frozen on disk before any TEST access
        json.dump(meta, f, indent=2)

    # --- TEST, once, only on request ------------------------------------------------------------------
    if args.evaluate_test:
        Xte, yte, rows_te = load_all(args.all_dir, "test", args.splits_dir)
        if args.limit:
            Xte, yte, rows_te = Xte[:args.limit], yte[:args.limit], rows_te.head(args.limit)
        for r in rows:
            t = evaluate_subset(Xtr, ytr, Xte, yte, selections[r["k"]], setting["k"], setting["metric"], n_classes)
            r.update(test_acc=t["acc"], test_macro_f1=t["macro_f1"], test_pred_ms_per_image=t["pred_ms_per_image"])
            if r["k"] == chosen:
                out = rows_te[["image_name", "label"]].copy()
                out["pred"] = t["pred"]
                out.to_csv(os.path.join(args.out, f"test_predictions_k{chosen}.csv"), index=False)
                np.savetxt(os.path.join(args.out, f"test_confusion_k{chosen}.csv"),
                           confusion_matrix(yte, t["pred"], n_classes), fmt="%d", delimiter=",")
            print(f"k={r['k']:3d}: TEST acc {100 * t['acc']:.2f}%  macro-F1 {t['macro_f1']:.4f}")
        meta["test_evaluated"] = True
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    table = pd.DataFrame(rows)
    table.insert(1, "chosen", table["k"] == chosen)
    table.insert(2, "knn_K", setting["k"])
    table.insert(3, "knn_metric", setting["metric"])
    table.to_csv(os.path.join(args.out, "table_1_4_mrmr.csv"), index=False)

    n_test = 3669
    cost = pd.DataFrame([{"k": r["k"], "selection_time_s": r["selection_time_s"],
                          "val_pred_ms_per_image": r["val_pred_ms_per_image"],
                          "memory_bytes_train_val_test_float32": (len(Xtr) + len(Xva) + n_test) * r["k"] * 4}
                         for r in rows])
    cost.to_csv(os.path.join(args.out, "table_1_5_mrmr_cost.csv"), index=False)
    pd.DataFrame([{"k": k, **{g: per_group[k].get(g, 0) for g in GROUP_ORDER}} for k in args.ks]) \
        .to_csv(os.path.join(args.out, "selected_features_per_descriptor.csv"), index=False)

    plot_val_vs_k(rows, full_val["acc"], chosen, setting, os.path.join(args.out, "fig_mrmr_val_acc_vs_k.png"))
    plot_per_group(per_group, args.ks, os.path.join(args.out, "fig_mrmr_selected_per_descriptor.png"),
                   set(count_by(all_cols, dictionary, feature_group)))
    print(f"Saved Table 1.4, cost, selected features, metadata and figures to {args.out}/")


if __name__ == "__main__":
    main()
