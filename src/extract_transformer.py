"""Method 2 cache: frozen Swin-Tiny features for any split, without scoring anything.

The TRAIN and VAL caches were already produced by run_transformer_baseline.py (features/transformer/).
The brief also needs TEST: this script extracts it with exactly the same frozen network and
preprocessing and saves it next to the others. Nothing is fitted and no TEST label is looked at,
so this is not TEST evaluation.

Usage (repository root):
    python src/extract_transformer.py                          # TEST only (TRAIN/VAL already cached)
    python src/extract_transformer.py --splits train val test  # rebuild every split (about 15-30 min on CPU)
    python src/extract_transformer.py --limit 5 --out features/transformer_smoke

Outputs (features/transformer/): transformer_<split>.npy, labels_<split>.npy, rows_<split>.csv,
feature_dictionary.json (if missing), extraction_cost.json (time per image, memory, model size, hardware).
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", nargs="+", default=["test"], choices=["train", "val", "test"])
    p.add_argument("--out", default="features/transformer")
    p.add_argument("--limit", type=int, default=None, help="smoke test: first N rows of each split")
    p.add_argument("--random-weights", action="store_true",
                   help="pipeline check without downloading weights; never use for official results")
    args = p.parse_args()

    import torch
    import torchvision
    from run_transformer_baseline import save_feature_dictionary
    from transformer import DEVICE, FEATURE_DIM, load_transformer, model_summary, transformer_features

    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    model = load_transformer(pretrained=not args.random_weights)
    load_s = time.perf_counter() - t0

    cost_path = os.path.join(args.out, "extraction_cost.json")
    meta = {}
    if os.path.exists(cost_path):
        with open(cost_path, encoding="utf-8") as f:
            meta = json.load(f)
    meta.setdefault("cost_per_split", {})

    for split in args.splits:
        df = data.load_split(split)
        if args.limit:
            df = df.head(args.limit).reset_index(drop=True)
        transformer_features(data.read_rgb(df.image_name.iloc[0]), model)    # warm-up, not timed
        X = np.empty((len(df), FEATURE_DIM), dtype=np.float32)
        total = 0.0
        t_wall = time.perf_counter()
        for i, name in enumerate(df.image_name):
            img = data.read_rgb(name)
            t = time.perf_counter()
            X[i] = transformer_features(img, model)
            total += time.perf_counter() - t
            if (i + 1) % 250 == 0 or i + 1 == len(df):
                print(f"  {split.upper()}: {i + 1}/{len(df)}  ({time.perf_counter() - t_wall:.0f}s)")
        if not np.all(np.isfinite(X)):
            raise ValueError(f"non-finite Swin-Tiny features in {split}")
        np.save(os.path.join(args.out, f"transformer_{split}.npy"), X)
        np.save(os.path.join(args.out, f"labels_{split}.npy"), df["label"].to_numpy())
        df.to_csv(os.path.join(args.out, f"rows_{split}.csv"), index=False)
        meta["cost_per_split"][split] = {
            "images": len(df), "ms_per_image": 1000 * total / max(len(df), 1),
            "wall_time_s_including_io": time.perf_counter() - t_wall,
            "matrix_shape": list(X.shape), "memory_bytes_float32": int(X.nbytes)}

    if not os.path.exists(os.path.join(args.out, "feature_dictionary.json")):
        from pathlib import Path
        save_feature_dictionary(Path(args.out))

    meta.update({
        "method": "Frozen transformer (Method 2)",
        "network": "torchvision swin_t, head replaced by nn.Identity, all parameters frozen, eval mode",
        "weights": "random (pipeline check only)" if args.random_weights else
                   "Swin_T_Weights.IMAGENET1K_V1 (swin_t-704ceda3.pth)",
        "input": "RGB -> bicubic resize 224x224 -> [0,1] -> ImageNet mean/std normalisation",
        "output": "768-d global-average-pooled features (after the final LayerNorm)",
        "model": model_summary(model),
        "model_load_s": load_s,
        "batch_size": 1,
        "timing_scope": "Per image: tensor conversion, resize, normalisation and forward pass. "
                        "Excludes JPEG decoding and model loading.",
        "hardware": {"device": str(DEVICE), "platform": platform.platform(), "processor": platform.processor(),
                     "cpu_count": os.cpu_count(), "torch": torch.__version__,
                     "torchvision": torchvision.__version__},
    })
    with open(cost_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"saved {args.splits} to {args.out}")


if __name__ == "__main__":
    main()
