"""Run Method 3 (BoVW) vocabulary selection on VAL and cache TRAIN/VAL/TEST matrices."""
import argparse
import json
import os
import platform
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

from bovw import (
    BoVWEncoder,
    build_bovw_feature_dictionary,
    extract_sift_descriptors,
    get_bovw_feature_names,
)
from data import load_split, read_rgb
from knn import Standardizer, one_nn_predict


def compute_macro_f1(y_true, y_pred, n_classes=37):
    """Macro-averaged F1 score across all classes."""
    f1s = []
    for c in range(n_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        denom = 2 * tp + fp + fn
        f1s.append(float(2 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def extract_split_sift(df, image_size=224):
    """Extract SIFT descriptors for every row in split DataFrame (preserving exact row order)."""
    sift = cv2.SIFT_create()
    descriptors_list = []
    zero_kp_count = 0
    total_kp = 0

    t0 = time.perf_counter()
    for img_name in df["image_name"]:
        rgb = read_rgb(img_name)
        _, desc = extract_sift_descriptors(rgb, image_size=image_size, sift=sift)
        descriptors_list.append(desc)
        n_kp = len(desc)
        total_kp += n_kp
        if n_kp == 0:
            zero_kp_count += 1
    elapsed = time.perf_counter() - t0

    stats = {
        "num_images": len(df),
        "total_time_s": round(elapsed, 4),
        "ms_per_image": round((elapsed / max(len(df), 1)) * 1000.0, 4),
        "avg_keypoints_per_image": round(total_kp / max(len(df), 1), 2),
        "zero_keypoint_images": zero_kp_count,
    }
    return descriptors_list, stats


def save_keypoint_figure(df, out_path, image_size=224, num_examples=4):
    """Save required report figure showing SIFT keypoints (scale & orientation) on TRAIN images."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sift = cv2.SIFT_create()

    # Pick examples from distinct breeds
    sample_rows = df.drop_duplicates(subset=["breed"]).head(num_examples)
    fig, axes = plt.subplots(1, len(sample_rows), figsize=(4 * len(sample_rows), 4.2))
    if len(sample_rows) == 1:
        axes = [axes]

    for ax, (_, row) in zip(axes, sample_rows.iterrows()):
        rgb = read_rgb(row["image_name"])
        resized = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
        kps, _ = extract_sift_descriptors(resized, image_size=None, sift=sift)
        vis = cv2.drawKeypoints(
            resized,
            kps,
            None,
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        )
        ax.imshow(vis)
        ax.set_title(f"{row['breed']}\n({len(kps)} keypoints)", fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run BoVW extraction and vocabulary selection.")
    parser.add_argument("--limit", type=int, default=None, help="Limit images per split for smoke test.")
    parser.add_argument("--image-size", type=int, default=224, help="Resize dimension before SIFT.")
    parser.add_argument("--max-desc", type=int, default=200, help="Max TRAIN descriptors per image.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--vocab-sizes", type=int, nargs="+", default=[100, 200, 500])
    args = parser.parse_args()

    is_smoke = args.limit is not None
    feat_dir = "features/bovw_smoke" if is_smoke else "features/bovw"
    res_dir = "results/bovw_smoke" if is_smoke else "results"
    os.makedirs(feat_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    train_df = load_split("train")
    val_df = load_split("val")
    test_df = load_split("test")

    if args.limit is not None:
        train_df = train_df.head(args.limit).reset_index(drop=True)
        val_df = val_df.head(args.limit).reset_index(drop=True)
        test_df = test_df.head(args.limit).reset_index(drop=True)

    print(f"[1/4] Extracting SIFT descriptors (image_size={args.image_size}x{args.image_size})...")
    train_desc, train_sift_stats = extract_split_sift(train_df, image_size=args.image_size)
    val_desc, val_sift_stats = extract_split_sift(val_df, image_size=args.image_size)
    print(f"      TRAIN: {train_sift_stats['ms_per_image']} ms/img | avg kps: {train_sift_stats['avg_keypoints_per_image']}")
    print(f"      VAL:   {val_sift_stats['ms_per_image']} ms/img | avg kps: {val_sift_stats['avg_keypoints_per_image']}")

    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()
    n_classes = int(max(y_train.max(), y_val.max())) + 1

    print(f"[2/4] Evaluating vocabulary sizes {args.vocab_sizes} on VAL (TRAIN-only fit + 1-NN)...")
    trial_rows = []
    encoders = {}
    cached_train = {}
    cached_val = {}

    for v in args.vocab_sizes:
        t_fit0 = time.perf_counter()
        enc = BoVWEncoder(
            vocab_size=v,
            max_desc_per_image=args.max_desc,
            image_size=args.image_size,
            seed=args.seed,
        ).fit(train_desc)
        fit_time_s = time.perf_counter() - t_fit0

        t_enc0 = time.perf_counter()
        X_train_raw = enc.transform(train_desc)
        X_val_raw = enc.transform(val_desc)
        encode_time_s = time.perf_counter() - t_enc0

        scaler = Standardizer().fit(X_train_raw)
        X_train_std = scaler.transform(X_train_raw)
        X_val_std = scaler.transform(X_val_raw)

        t_pred0 = time.perf_counter()
        val_pred = one_nn_predict(X_train_std, y_train, X_val_std)
        pred_time_s = time.perf_counter() - t_pred0

        val_acc = float((val_pred == y_val).mean())
        val_f1 = compute_macro_f1(y_val, val_pred, n_classes=n_classes)

        print(f"      V={v:3d} -> VAL 1-NN Acc: {val_acc * 100:.2f}% | Macro-F1: {val_f1:.4f} | Fit: {fit_time_s:.2f}s")
        trial_rows.append({
            "vocab_size": v,
            "val_1nn_acc": round(val_acc, 6),
            "val_1nn_acc_pct": round(val_acc * 100.0, 2),
            "val_1nn_macro_f1": round(val_f1, 6),
            "vocab_fit_time_s": round(fit_time_s, 4),
            "encode_train_val_time_s": round(encode_time_s, 4),
            "val_1nn_pred_time_s": round(pred_time_s, 4),
        })
        encoders[v] = enc
        cached_train[v] = X_train_raw
        cached_val[v] = X_val_raw

    # Choose best vocabulary size on VAL (tie-breaker: smaller V)
    best_trial = max(trial_rows, key=lambda r: (r["val_1nn_acc"], -r["vocab_size"]))
    best_v = best_trial["vocab_size"]
    best_enc = encoders[best_v]
    print(f"[3/4] Selected vocabulary size on VAL: V={best_v} (Acc={best_trial['val_1nn_acc_pct']}%)")

    # Extract and encode TEST using fixed chosen vocabulary (NO evaluation on TEST)
    test_desc, test_sift_stats = extract_split_sift(test_df, image_size=args.image_size)
    t_test_enc0 = time.perf_counter()
    X_test_raw = best_enc.transform(test_desc)
    test_encode_time_s = time.perf_counter() - t_test_enc0

    X_train_raw = cached_train[best_v]
    X_val_raw = cached_val[best_v]

    # Sanity checks before saving
    for name, mat in [("train", X_train_raw), ("val", X_val_raw), ("test", X_test_raw)]:
        assert mat.dtype == np.float32
        assert mat.shape[1] == best_v
        assert np.all(np.isfinite(mat)), f"Non-finite values in {name}"

    print(f"[4/4] Saving caches to {feat_dir}/ and results to {res_dir}/...")
    np.save(os.path.join(feat_dir, "bovw_train.npy"), X_train_raw)
    np.save(os.path.join(feat_dir, "bovw_val.npy"), X_val_raw)
    np.save(os.path.join(feat_dir, "bovw_test.npy"), X_test_raw)

    np.save(os.path.join(feat_dir, "labels_train.npy"), y_train)
    np.save(os.path.join(feat_dir, "labels_val.npy"), y_val)
    np.save(os.path.join(feat_dir, "labels_test.npy"), y_test)

    train_df.to_csv(os.path.join(feat_dir, "rows_train.csv"), index=False)
    val_df.to_csv(os.path.join(feat_dir, "rows_val.csv"), index=False)
    test_df.to_csv(os.path.join(feat_dir, "rows_test.csv"), index=False)

    np.save(os.path.join(feat_dir, "vocabulary_centers.npy"), best_enc.kmeans_.cluster_centers_.astype(np.float32))

    feat_dict = build_bovw_feature_dictionary(
        vocab_size=best_v,
        image_size=args.image_size,
        max_desc_per_image=args.max_desc,
        seed=args.seed,
    )
    with open(os.path.join(feat_dir, "feature_dictionary.json"), "w", encoding="utf-8") as f:
        json.dump(feat_dict, f, indent=2)

    pd.DataFrame(trial_rows).to_csv(os.path.join(res_dir, "bovw_vocab_trials.csv"), index=False)

    metadata = {
        "selected_vocab_size": best_v,
        "image_size": args.image_size,
        "max_desc_per_image": args.max_desc,
        "seed": args.seed,
        "kmeans_implementation": "sklearn.cluster.MiniBatchKMeans",
        "kmeans_params": {
            "n_clusters": best_v,
            "batch_size": 4096,
            "n_init": 3,
            "max_iter": 100,
            "random_state": args.seed,
        },
        "sift_extraction": {
            "train": train_sift_stats,
            "val": val_sift_stats,
            "test": test_sift_stats,
        },
        "test_encode_time_s": round(test_encode_time_s, 4),
        "matrix_shapes": {
            "train": list(X_train_raw.shape),
            "val": list(X_val_raw.shape),
            "test": list(X_test_raw.shape),
        },
        "memory_bytes": {
            "train": int(X_train_raw.nbytes),
            "val": int(X_val_raw.nbytes),
            "test": int(X_test_raw.nbytes),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "opencv": cv2.__version__,
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
        },
    }
    with open(os.path.join(res_dir, "bovw_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    fig_path = os.path.join(res_dir, "figures", "bovw_keypoints.png")
    save_keypoint_figure(train_df, fig_path, image_size=args.image_size, num_examples=4)
    print("Done! All BoVW caches, CSVs, metadata, and keypoint figures saved.")


if __name__ == "__main__":
    main()
