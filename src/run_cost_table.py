"""Table 1.5 (cost) and the Milestone 1 accuracy-versus-cost figure.

Collects the cost numbers that the other scripts measured; it does not time anything itself:
    method rows  <- features/handcrafted/extraction_cost.json, features/transformer/extraction_cost.json
                    (falls back to features/transformer/transformer_baseline.csv), results/bovw_metadata.json
                    + results/bovw_vocab_trials.csv
    mRMR rows    <- results/mrmr/table_1_5_mrmr_cost.csv, results/mrmr/mrmr_metadata.json
    K-NN rows    <- results/knn/table_1_5_knn_cost.csv, results/knn/knn_decisions.json
Missing sources are skipped with a warning.

Outputs: results/table_1_5_cost.csv and results/fig_accuracy_vs_cost_m1.png
(VAL accuracy of the chosen K-NN against extraction + prediction time per image, one point per feature set).

Usage (repository root):  python src/run_cost_table.py
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _json(path):
    if not os.path.exists(path):
        print(f"WARNING: {path} missing, skipped")
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _hw(h):
    if not h:
        return ""
    parts = [h.get("device", ""), h.get("processor", ""), h.get("platform", "")]
    if h.get("cpu_count"):
        parts.append(f"{h['cpu_count']} logical CPUs")
    return "; ".join(p for p in parts if p)


def _mb(nbytes):
    return nbytes / 2 ** 20 if nbytes is not None else np.nan


def method_rows(features, results):
    rows, ms = [], {}
    hc = _json(os.path.join(features, "handcrafted", "extraction_cost.json"))
    if hc:
        c = hc["cost_per_split"]
        n = sum(v["images"] for v in c.values())
        w = lambda key: sum(v[key] * v["images"] for v in c.values()) / n  # noqa: E731
        mem = sum(v["memory_bytes_float32"] for v in c.values())
        dims = {d: r[1] - r[0] + 1 for d, r in hc["column_ranges_inclusive"].items()}
        keys = {"Colour": "color", "LBP": "lbp", "GLCM": "glcm", "HOG": "hog", "Pooled HOG": "pooled_hog"}
        for d, k in keys.items():
            ms[d] = w("preprocessing_ms_per_image") + w(f"{k}_ms_per_image")
            rows.append({"block": "method", "item": f"Handcrafted: {d}", "extraction_ms_per_image": ms[d],
                         "memory_mb": mem * dims[d] / hc["n_features"] / 2 ** 20,
                         "notes": "includes 64x64 resize + median 3x3", "hardware": _hw(hc["hardware"])})
        ms["All handcrafted"] = w("total_ms_per_image")
        rows.append({"block": "method", "item": "Handcrafted: all", "extraction_ms_per_image": ms["All handcrafted"],
                     "memory_mb": _mb(mem), "notes": hc["timing_scope"], "hardware": _hw(hc["hardware"])})

    tr = _json(os.path.join(features, "transformer", "extraction_cost.json"))
    base = os.path.join(features, "transformer", "transformer_baseline.csv")
    if tr and tr.get("cost_per_split"):
        c = tr["cost_per_split"]
        n = sum(v["images"] for v in c.values())
        ms["Backbone (Swin-Tiny)"] = sum(v["ms_per_image"] * v["images"] for v in c.values()) / n
        mem = sum(v["memory_bytes_float32"] for v in c.values())
        model = tr.get("model", {})
        rows.append({"block": "method", "item": "Swin-Tiny (frozen)", "extraction_ms_per_image": ms["Backbone (Swin-Tiny)"],
                     "memory_mb": _mb(mem), "model_size_mb": model.get("size_mb_backbone"),
                     "notes": f"splits {sorted(c)}; batch 1; {tr['timing_scope']}", "hardware": _hw(tr["hardware"])})
    elif os.path.exists(base):
        b = pd.read_csv(base).iloc[0]
        ms["Backbone (Swin-Tiny)"] = float(b.ms_per_image)
        hw = _json(os.path.join(features, "transformer", "hardware.json"))
        rows.append({"block": "method", "item": "Swin-Tiny (frozen)", "extraction_ms_per_image": float(b.ms_per_image),
                     "memory_mb": _mb(2944 * 768 * 4 + 736 * 768 * 4),
                     "notes": "TRAIN+VAL run only (run_transformer_baseline.py); batch 1", "hardware": _hw(hw)})

    bv = _json(os.path.join(results, "bovw_metadata.json"))
    if bv:
        s = bv["sift_extraction"]
        n = sum(v["num_images"] for v in s.values())
        ms["BoVW"] = sum(v["ms_per_image"] * v["num_images"] for v in s.values()) / n
        trials = os.path.join(results, "bovw_vocab_trials.csv")
        fit = ""
        if os.path.exists(trials):
            t = pd.read_csv(trials)
            sel = t[t.vocab_size == bv["selected_vocab_size"]].iloc[0]
            fit = f"; k-means vocabulary fit {sel.vocab_fit_time_s:.1f} s (TRAIN, V={bv['selected_vocab_size']})"
        rows.append({"block": "method", "item": f"BoVW (SIFT, V={bv['selected_vocab_size']})",
                     "extraction_ms_per_image": ms["BoVW"], "memory_mb": _mb(sum(bv["memory_bytes"].values())),
                     "notes": "SIFT on 224x224 grey, includes image loading" + fit,
                     "hardware": _hw(bv.get("environment"))})
    if "All handcrafted" in ms and "Backbone (Swin-Tiny)" in ms and "BoVW" in ms:
        ms["ALL"] = ms["All handcrafted"] + ms["Backbone (Swin-Tiny)"] + ms["BoVW"]
    return rows, ms


def mrmr_rows(results):
    path = os.path.join(results, "mrmr", "table_1_5_mrmr_cost.csv")
    if not os.path.exists(path):
        print(f"WARNING: {path} missing, skipped")
        return []
    meta = _json(os.path.join(results, "mrmr", "mrmr_metadata.json")) or {}
    out = []
    for _, r in pd.read_csv(path).iterrows():
        out.append({"block": "mRMR", "item": f"mRMR k={int(r.k)} on ALL", "selection_time_s": r.selection_time_s,
                    "prediction_ms_per_image": r.val_pred_ms_per_image,
                    "memory_mb": _mb(r.memory_bytes_train_val_test_float32),
                    "notes": "selection fitted on TRAIN; prediction = chosen K-NN on VAL",
                    "hardware": _hw(meta.get("hardware"))})
    return out


def knn_rows(results):
    path = os.path.join(results, "knn", "table_1_5_knn_cost.csv")
    if not os.path.exists(path):
        print(f"WARNING: {path} missing, skipped")
        return []
    dec = _json(os.path.join(results, "knn", "knn_decisions.json")) or {}
    df = pd.read_csv(path)
    out = []
    for (s, m, k), g in df.groupby(["feature_set", "metric", "k"], sort=False):
        out.append({"block": "K-NN", "item": f"{s}: {m} K={k}", "prediction_ms_per_image": g.pred_ms_per_image.mean(),
                    "notes": "VAL queries against all TRAIN images", "hardware": _hw(dec.get("hardware"))})
    return out


def plot_accuracy_vs_cost(results, ms, path):
    t = os.path.join(results, "knn", "table_1_2_feature_sets_val.csv")
    c = os.path.join(results, "knn", "table_1_5_knn_cost.csv")
    if not os.path.exists(t) or not ms:
        print("WARNING: accuracy-vs-cost figure skipped (needs results/knn and method costs)")
        return
    acc = pd.read_csv(t)
    cost = pd.read_csv(c)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for _, r in acc.iterrows():
        if r.feature_set not in ms:
            continue
        pred = cost[(cost.feature_set == r.feature_set) & (cost.metric == r.knn_metric) & (cost.k == r.knn_k)]
        total = ms[r.feature_set] + (float(pred.pred_ms_per_image.iloc[0]) if len(pred) else 0.0)
        ax.scatter(total, 100 * r.val_knn_acc, s=40)
        ax.annotate(r.feature_set, (total, 100 * r.val_knn_acc), fontsize=8, xytext=(4, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("extraction + K-NN prediction time per image (ms, log scale)")
    ax.set_ylabel("VAL accuracy, chosen K-NN (%)")
    ax.set_title("Milestone 1: accuracy versus cost")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", default="features")
    p.add_argument("--results", default="results")
    args = p.parse_args()
    rows, ms = method_rows(args.features, args.results)
    rows += mrmr_rows(args.results) + knn_rows(args.results)
    if not rows:
        sys.exit("no cost sources found")
    cols = ["block", "item", "extraction_ms_per_image", "selection_time_s", "prediction_ms_per_image", "memory_mb",
            "model_size_mb", "notes", "hardware"]
    df = pd.DataFrame(rows).reindex(columns=cols)
    df.to_csv(os.path.join(args.results, "table_1_5_cost.csv"), index=False)
    plot_accuracy_vs_cost(args.results, ms, os.path.join(args.results, "fig_accuracy_vs_cost_m1.png"))
    print(df[["block", "item", "extraction_ms_per_image", "selection_time_s", "prediction_ms_per_image"]]
          .to_string(index=False, max_rows=30))


if __name__ == "__main__":
    main()
