"""Tables 1.2 and 1.3: 1-NN and tuned K-NN for every Milestone 1 feature set.

For each of the nine feature sets (colour, LBP, GLCM, HOG, pooled HOG, all handcrafted, Swin-Tiny, BoVW, ALL):
  1. load the raw cached matrices; the five single descriptors are column slices of the handcrafted cache
  2. standardise with TRAIN mean/std only (knn.Standardizer)
  3. 1-NN (Euclidean) on VAL
  4. grid search on VAL: K in {3, 5, 9, 15} x {euclidean, cosine}, uniform votes, ties -> nearest neighbour;
     the chosen setting is the best VAL accuracy (ties: Euclidean first, then the smaller K, as knn.grid_search)
  5. the choices are written to results/knn/knn_decisions.json BEFORE any TEST row is read
  6. only with --evaluate-test: 1-NN and the frozen K-NN setting are scored on TEST once

Usage (repository root):
    python src/run_knn_tables.py                       # VAL only: grid, choices, figures
    python src/run_knn_tables.py --evaluate-test       # once, after every VAL decision of Milestone 1 is frozen
    python src/run_knn_tables.py --sets "BoVW" "Backbone (Swin-Tiny)"   # subset (e.g. while caches are missing)

Feature sets whose cache is missing are skipped with a warning, so the script can run on partial caches.
Outputs go to results/knn/ (see README section 9).
"""
import argparse
import json
import os
import platform
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import knn  # noqa: E402
import metrics  # noqa: E402
from m1_config import CACHES, FEATURE_ROOT, FEATURE_SETS, KNN_KS, KNN_METRICS, N_CLASSES  # noqa: E402
from mrmr_select import feature_group  # noqa: E402


# ------------------------------------------------------------------ loading
def cache_paths(cache, split, root=FEATURE_ROOT):
    folder, prefix = CACHES[cache]
    d = os.path.join(root, folder)
    return (os.path.join(d, f"{prefix}_{split}.npy"), os.path.join(d, f"labels_{split}.npy"),
            os.path.join(d, f"rows_{split}.csv"), os.path.join(d, "feature_dictionary.json"))


def cache_available(cache, splits, root=FEATURE_ROOT):
    return all(os.path.exists(p) for s in splits for p in cache_paths(cache, s, root))


def set_columns(cache, group, root=FEATURE_ROOT):
    """Column indices of a feature set inside its cache, and their names."""
    with open(cache_paths(cache, "train", root)[3], encoding="utf-8") as f:
        dictionary = json.load(f)
    if group is None:
        cols = np.arange(len(dictionary))
    else:
        cols = np.array([i for i, e in enumerate(dictionary) if feature_group(e) == group])
    if len(cols) == 0:
        raise ValueError(f"no columns of group {group!r} in cache {cache!r}")
    return cols, [dictionary[i]["name"] for i in cols]


def load_set(name, split, split_dir="splits", root=FEATURE_ROOT, limit=None):
    """Raw (X, y) of one feature set and split, after checking rows and labels against the split file."""
    cache, group = FEATURE_SETS[name]
    xp, yp, rp, _ = cache_paths(cache, split, root)
    X = np.load(xp, mmap_mode="r")
    y = np.load(yp)
    rows = pd.read_csv(rp)
    ref = pd.read_csv(os.path.join(split_dir, f"{split}.csv"))
    n = len(ref) if limit is None else min(limit, len(ref))
    if limit is None and len(rows) != len(ref):
        raise ValueError(f"{name}/{split}: {len(rows)} cached rows, split file has {len(ref)}")
    if not (np.array_equal(rows.image_name.to_numpy()[:n], ref.image_name.to_numpy()[:n])
            and np.array_equal(y[:n], ref.label.to_numpy()[:n])):
        raise ValueError(f"{name}/{split}: row order or labels differ from {split_dir}/{split}.csv")
    cols, _ = set_columns(cache, group, root)
    Xs = np.asarray(X[:n][:, cols], dtype=np.float32)
    if not np.all(np.isfinite(Xs)):
        raise ValueError(f"{name}/{split}: non-finite values")
    return Xs, y[:n]


# ------------------------------------------------------------------ evaluation
def evaluate_val(Xtr, ytr, Xva, yva, ks=KNN_KS, metrics_=KNN_METRICS):
    """1-NN + full grid on VAL. Returns (one_nn dict, grid rows, best row, {(metric,k): predictions})."""
    preds = {}
    t = time.perf_counter()
    p1 = knn.one_nn_predict(Xtr, ytr, Xva)
    one = {"val_acc": metrics.accuracy(yva, p1), "val_macro_f1": metrics.macro_f1(yva, p1, N_CLASSES),
           "pred_ms_per_image": 1000 * (time.perf_counter() - t) / len(yva)}
    preds[("euclidean", 1)] = p1
    rows = []
    for metric in metrics_:
        for k in ks:
            t = time.perf_counter()
            p = knn.knn_predict(Xtr, ytr, Xva, k=k, metric=metric, n_classes=N_CLASSES)
            ms = 1000 * (time.perf_counter() - t) / len(yva)
            preds[(metric, k)] = p
            rows.append({"metric": metric, "k": k, "val_acc": metrics.accuracy(yva, p),
                         "val_macro_f1": metrics.macro_f1(yva, p, N_CLASSES), "pred_ms_per_image": ms})
    best = max(rows, key=lambda r: (r["val_acc"], -list(metrics_).index(r["metric"]), -r["k"]))
    return one, rows, best, preds


def plot_val_vs_k(grid_df, path):
    sets = list(dict.fromkeys(grid_df.feature_set))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, metric in zip(axes, KNN_METRICS):
        for s in sets:
            g = grid_df[(grid_df.feature_set == s) & (grid_df.metric == metric)].sort_values("k")
            ax.plot(g.k, 100 * g.val_acc, marker="o", label=s)
        ax.set_title(f"{metric.capitalize()} distance")
        ax.set_xlabel("K")
        ax.set_xticks(list(KNN_KS))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("VAL accuracy (%)")
    axes[1].legend(fontsize=8, loc="best")
    fig.suptitle("K-NN VAL accuracy versus K for every feature set (TRAIN-only standardisation)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_confusions(cms, path, title):
    n = len(cms)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.6 * rows), squeeze=False)
    for ax, (name, (cm, acc)) in zip(axes.ravel(), cms.items()):
        norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"{name} ({100 * acc:.1f}%)", fontsize=10)
        ax.set_xlabel("predicted breed")
        ax.set_ylabel("true breed")
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def hardware():
    return {"platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
            "python": platform.python_version(), "numpy": np.__version__,
            "timing_scope": "Prediction only (distances + vote) for all query images, divided by their number; "
                            "features already standardised and in memory; chunks of 512 queries."}


# ------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+", default=list(FEATURE_SETS), choices=list(FEATURE_SETS))
    p.add_argument("--out", default="results/knn")
    p.add_argument("--splits-dir", default="splits")
    p.add_argument("--features", default=FEATURE_ROOT)
    p.add_argument("--evaluate-test", action="store_true", help="final TEST run, once, with the frozen choices")
    p.add_argument("--limit", type=int, default=None, help="smoke test: first N rows of each split")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    decisions_path = os.path.join(args.out, "knn_decisions.json")

    needed = ["train", "val"] + (["test"] if args.evaluate_test else [])
    sets = []
    for s in args.sets:
        if cache_available(FEATURE_SETS[s][0], needed, args.features):
            sets.append(s)
        else:
            print(f"WARNING: skipping {s}: cache '{FEATURE_SETS[s][0]}' missing for {needed}")
    if not sets:
        sys.exit("no feature set has the caches it needs")

    if args.evaluate_test:
        with open(decisions_path, encoding="utf-8") as f:
            decisions = json.load(f)
        missing = [s for s in sets if s not in decisions["chosen"]]
        if missing:
            sys.exit(f"no frozen VAL choice for {missing}; run without --evaluate-test first")

    grid_rows, summary, val_cms, test_cms, chosen = [], [], {}, {}, {}
    for s in sets:
        Xtr_raw, ytr = load_set(s, "train", args.splits_dir, args.features, args.limit)
        Xva_raw, yva = load_set(s, "val", args.splits_dir, args.features, args.limit)
        scaler = knn.Standardizer().fit(Xtr_raw)                     # TRAIN statistics only
        Xtr, Xva = scaler.transform(Xtr_raw), scaler.transform(Xva_raw)
        one, rows, best, preds = evaluate_val(Xtr, ytr, Xva, yva)
        if args.evaluate_test:                                       # use the frozen choice, never re-choose
            best = next(r for r in rows if r["metric"] == decisions["chosen"][s]["metric"]
                        and r["k"] == decisions["chosen"][s]["k"])
        chosen[s] = {"metric": best["metric"], "k": best["k"], "val_acc": best["val_acc"]}
        for r in rows:
            grid_rows.append({"feature_set": s, **r, "chosen": r is best})
        row = {"feature_set": s, "n_features": Xtr.shape[1], "n_train": len(ytr), "n_val": len(yva),
               "val_1nn_acc": one["val_acc"], "val_1nn_macro_f1": one["val_macro_f1"],
               "knn_metric": best["metric"], "knn_k": best["k"],
               "val_knn_acc": best["val_acc"], "val_knn_macro_f1": best["val_macro_f1"],
               "memory_train_mb_float32": Xtr.nbytes / 2 ** 20}
        val_cms[s] = (metrics.confusion_matrix(yva, preds[(best["metric"], best["k"])], N_CLASSES), best["val_acc"])
        np.savetxt(os.path.join(args.out, f"confusion_val_{_slug(s)}.csv"), val_cms[s][0], fmt="%d", delimiter=",")

        if args.evaluate_test:
            Xte_raw, yte = load_set(s, "test", args.splits_dir, args.features, args.limit)
            Xte = scaler.transform(Xte_raw)
            t = time.perf_counter()
            p1 = knn.one_nn_predict(Xtr, ytr, Xte)
            t1 = 1000 * (time.perf_counter() - t) / len(yte)
            t = time.perf_counter()
            pk = knn.knn_predict(Xtr, ytr, Xte, k=best["k"], metric=best["metric"], n_classes=N_CLASSES)
            tk = 1000 * (time.perf_counter() - t) / len(yte)
            row.update({"n_test": len(yte),
                        "test_1nn_acc": metrics.accuracy(yte, p1), "test_1nn_macro_f1": metrics.macro_f1(yte, p1, N_CLASSES),
                        "test_knn_acc": metrics.accuracy(yte, pk), "test_knn_macro_f1": metrics.macro_f1(yte, pk, N_CLASSES),
                        "test_1nn_pred_ms_per_image": t1, "test_knn_pred_ms_per_image": tk})
            test_cms[s] = (metrics.confusion_matrix(yte, pk, N_CLASSES), row["test_knn_acc"])
            np.savetxt(os.path.join(args.out, f"confusion_test_{_slug(s)}.csv"), test_cms[s][0], fmt="%d", delimiter=",")
        summary.append(row)
        print(f"{s:22s} d={Xtr.shape[1]:5d}  1-NN VAL {100 * one['val_acc']:6.2f}%  "
              f"K-NN VAL {100 * best['val_acc']:6.2f}% ({best['metric']}, K={best['k']})"
              + (f"  TEST 1-NN {100 * row['test_1nn_acc']:.2f}%  K-NN {100 * row['test_knn_acc']:.2f}%"
                 if args.evaluate_test else ""))

    grid_df = pd.DataFrame(grid_rows)
    summary_df = pd.DataFrame(summary)
    grid_df.to_csv(os.path.join(args.out, "table_1_3_knn_grid_val.csv"), index=False)
    plot_val_vs_k(grid_df, os.path.join(args.out, "fig_val_acc_vs_k.png"))
    plot_confusions(val_cms, os.path.join(args.out, "fig_confusion_val.png"),
                    "VAL confusion matrices, chosen K-NN setting (row-normalised)")
    cost = grid_df[["feature_set", "metric", "k", "pred_ms_per_image"]].copy()
    cost.to_csv(os.path.join(args.out, "table_1_5_knn_cost.csv"), index=False)

    if not args.evaluate_test:
        decisions = {"rule": "highest VAL accuracy; ties -> Euclidean, then smaller K",
                     "chosen": chosen, "limit": args.limit, "hardware": hardware(),
                     "test_evaluated": False}
        if os.path.exists(decisions_path):           # keep choices of sets not run this time
            with open(decisions_path, encoding="utf-8") as f:
                old = json.load(f)
            decisions["chosen"] = {**old.get("chosen", {}), **chosen}
        with open(decisions_path, "w", encoding="utf-8") as f:
            json.dump(decisions, f, indent=2)
        summary_df.to_csv(os.path.join(args.out, "table_1_2_feature_sets_val.csv"), index=False)
    else:
        decisions["test_evaluated"] = True
        decisions["test_hardware"] = hardware()
        with open(decisions_path, "w", encoding="utf-8") as f:
            json.dump(decisions, f, indent=2)
        summary_df.to_csv(os.path.join(args.out, "table_1_2_feature_sets.csv"), index=False)
        chosen_df = summary_df[["feature_set", "knn_metric", "knn_k", "val_knn_acc", "test_knn_acc"]]
        chosen_df.to_csv(os.path.join(args.out, "table_1_3_chosen_test.csv"), index=False)
        plot_confusions(test_cms, os.path.join(args.out, "fig_confusion_test.png"),
                        "TEST confusion matrices, chosen K-NN setting (row-normalised)")
    print(f"saved to {args.out}")


def _slug(name):
    return "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_").replace("__", "_")


if __name__ == "__main__":
    main()
