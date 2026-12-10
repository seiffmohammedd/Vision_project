"""Method 1 final cache: handcrafted features for TRAIN, VAL and TEST with the frozen settings.

Settings (all chosen on VAL, see m1_config.py and README section 5):
    preprocessing : resize to 64x64 (INTER_AREA) -> median 3x3
    descriptors   : colour (8 bins), uniform LBP (R=1, P=16, 4x4 grid), GLCM (16 levels, d=1,2,3,
                    0/45/90/135 deg), HOG (8x8 cells, 2x2 blocks, 9 bins, L2-Hys), pooled HOG (4x4 grid)

Extraction is label-independent and nothing is fitted, so caching TEST here is not TEST evaluation.

Outputs (features/handcrafted/):
    handcrafted_{train,val,test}.npy   raw float32 matrices (images x 2330), split-file row order
    labels_{train,val,test}.npy, rows_{train,val,test}.csv
    feature_dictionary.json            one entry per column (index, name, method, descriptor, calculation,
                                       preprocessing, resolution, parameters)
    extraction_cost.json               time per image (preprocessing and each descriptor), memory, hardware

Usage (repository root):
    python src/extract_handcrafted.py                 # official cache
    python src/extract_handcrafted.py --limit 20      # smoke test -> features/handcrafted_smoke/
"""
import argparse
import json
import os
import platform
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
import handcrafted as hc  # noqa: E402
from m1_config import (HANDCRAFTED_FILTER, HANDCRAFTED_KSIZE, HANDCRAFTED_PREPROCESSING,  # noqa: E402
                       HANDCRAFTED_SIZE)
from preprocess import preprocess  # noqa: E402

DESCRIPTOR_ORDER = ("color", "lbp", "glcm", "hog", "pooled_hog")
DESCRIPTOR_LABEL = {"color": "Colour", "lbp": "LBP", "glcm": "GLCM", "hog": "HOG", "pooled_hog": "Pooled HOG"}


def preprocess_final(img):
    return preprocess(img, size=HANDCRAFTED_SIZE, filt=HANDCRAFTED_FILTER, ksize=HANDCRAFTED_KSIZE)


def extract_one(img):
    """Return (vector, {descriptor: seconds}, preprocessing seconds) for one RGB image."""
    t0 = time.perf_counter()
    x = preprocess_final(img)
    t_pre = time.perf_counter() - t0
    parts, times = [], {}
    funcs = {
        "color": lambda im: hc.color_features(im, bins=hc.COLOR_BINS),
        "lbp": lambda im: hc.lbp_features(im, radius=hc.LBP_RADIUS, neighbors=hc.LBP_NEIGHBORS, grid=hc.LBP_GRID),
        "glcm": lambda im: hc.glcm_features(im, levels=hc.GLCM_LEVELS, distances=hc.GLCM_DISTANCES,
                                            angles=hc.GLCM_ANGLES),
        "hog": lambda im: hc.hog(im, cell=8, block=2, nbins=9),
        "pooled_hog": lambda im: hc.pooled_hog(im, cell=8, nbins=9, grid=4),
    }
    for name in DESCRIPTOR_ORDER:
        t = time.perf_counter()
        parts.append(np.asarray(funcs[name](x), dtype=np.float32))
        times[name] = time.perf_counter() - t
    return np.concatenate(parts), times, t_pre


# ------------------------------------------------------------------ feature dictionary
_CH = {"R": "red (RGB, 0-255)", "G": "green (RGB, 0-255)", "B": "blue (RGB, 0-255)",
       "H": "hue (OpenCV HSV, 0-179)", "S": "saturation (OpenCV HSV, 0-255)", "V": "value (OpenCV HSV, 0-255)"}
_STAT = {"mean": "Mean", "std": "Population standard deviation",
         "skewness": "Skewness E[z^3] (0 for a constant channel)",
         "kurtosis": "Kurtosis E[z^4], not excess (0 for a constant channel)"}
_GLCM = {"contrast": "sum P(i,j)(i-j)^2", "homogeneity": "sum P(i,j)/(1+|i-j|)", "energy": "sum P(i,j)^2",
         "correlation": "sum (i-mu_i)(j-mu_j)P(i,j)/(sigma_i sigma_j)", "entropy": "-sum P log2 P"}


def describe(name):
    """(descriptor, calculation) for one handcrafted feature name."""
    m = re.fullmatch(r"([RGBHSV])_(mean|std|skewness|kurtosis)", name)
    if m:
        return "Colour", f"{_STAT[m[2]]} of the {_CH[m[1]]} channel over all pixels"
    m = re.fullmatch(r"([RGBH])_hist_(\d+)", name)
    if m:
        hi = 180 if m[1] == "H" else 256
        w = hi / hc.COLOR_BINS
        b = int(m[2])
        return "Colour", (f"L1-normalised {hc.COLOR_BINS}-bin histogram of the {_CH[m[1]]} channel, bin {b} "
                          f"= fraction of pixels with value in [{b * w:g}, {(b + 1) * w:g})")
    m = re.fullmatch(r"LBP_global_bin_(\d+)", name)
    if m:
        return "LBP", (f"Uniform LBP (R={hc.LBP_RADIUS}, P={hc.LBP_NEIGHBORS}, bilinear circular sampling on grey) "
                       f"L1-normalised histogram over the whole image, bin {m[1]} "
                       f"(bins 0..P = uniform patterns by number of 1s, bin P+1 = non-uniform)")
    m = re.fullmatch(r"LBP_cell_(\d+)_(\d+)_bin_(\d+)", name)
    if m:
        return "LBP", (f"Uniform LBP (R={hc.LBP_RADIUS}, P={hc.LBP_NEIGHBORS}) L1-normalised histogram of grid cell "
                       f"(row {m[1]}, col {m[2]}) of a {hc.LBP_GRID}x{hc.LBP_GRID} grid, bin {m[3]}")
    m = re.fullmatch(r"GLCM_d(\d+)_a(\d+)_(\w+)", name)
    if m:
        return "GLCM", (f"{m[3].capitalize()} ({_GLCM[m[3]]}) of the symmetric normalised GLCM of the grey image "
                        f"quantised to {hc.GLCM_LEVELS} levels, offset distance {m[1]} px at {m[2]} deg")
    m = re.fullmatch(r"hog_block(\d+)_(\d+)_cell(\d)(\d)_ori(\d+)", name)
    if m:
        return "HOG", (f"HOG: block ({m[1]},{m[2]}) of 2x2 cells (stride 1 cell), cell ({m[3]},{m[4]}) in the "
                       f"block, unsigned orientation bin {m[5]} of 9 (20 deg each); 8x8-pixel cells, magnitude votes "
                       f"from [-1,0,1] gradients, L2-Hys block normalisation (clip 0.2)")
    m = re.fullmatch(r"pooledhog_region(\d+)_(\d+)_ori(\d+)", name)
    if m:
        return "Pooled HOG", (f"Pooled HOG: sum of 8x8-cell orientation histograms over region ({m[1]},{m[2]}) of a "
                              f"4x4 grid, orientation bin {m[3]} of 9, L2-normalised per region")
    raise ValueError(f"unknown handcrafted feature name: {name}")


def build_dictionary(names):
    params = {
        "Colour": {"bins": hc.COLOR_BINS},
        "LBP": {"radius": hc.LBP_RADIUS, "neighbors": hc.LBP_NEIGHBORS, "grid": hc.LBP_GRID},
        "GLCM": {"levels": hc.GLCM_LEVELS, "distances": list(hc.GLCM_DISTANCES), "angles": list(hc.GLCM_ANGLES)},
        "HOG": {"cell": 8, "block": 2, "nbins": 9, "normalisation": "L2-Hys"},
        "Pooled HOG": {"cell": 8, "nbins": 9, "grid": 4},
    }
    out = []
    for i, n in enumerate(names):
        desc, calc = describe(n)
        out.append({"index": i, "name": n, "method": "Handcrafted", "descriptor": desc, "calculation": calc,
                    "preprocessing": HANDCRAFTED_PREPROCESSING,
                    "resolution": [HANDCRAFTED_SIZE, HANDCRAFTED_SIZE], "parameters": params[desc]})
    return out


# ------------------------------------------------------------------ main
def extract_split(df, label):
    n_feat = len(hc.handcrafted_names(HANDCRAFTED_SIZE))
    X = np.empty((len(df), n_feat), dtype=np.float32)
    totals = {k: 0.0 for k in DESCRIPTOR_ORDER}
    pre_total = 0.0
    t0 = time.perf_counter()
    for i, name in enumerate(df["image_name"]):
        v, times, t_pre = extract_one(data.read_rgb(name))
        if v.shape != (n_feat,) or not np.all(np.isfinite(v)):
            raise ValueError(f"bad feature vector for {name}")
        X[i] = v
        pre_total += t_pre
        for k in totals:
            totals[k] += times[k]
        if (i + 1) % 500 == 0 or i + 1 == len(df):
            print(f"  {label}: {i + 1}/{len(df)}  ({time.perf_counter() - t0:.0f}s)")
    n = max(len(df), 1)
    cost = {"images": len(df), "preprocessing_ms_per_image": 1000 * pre_total / n,
            **{f"{k}_ms_per_image": 1000 * totals[k] / n for k in DESCRIPTOR_ORDER},
            "total_ms_per_image": 1000 * (pre_total + sum(totals.values())) / n,
            "wall_time_s_including_io": time.perf_counter() - t0}
    return X, cost


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    p.add_argument("--limit", type=int, default=None, help="smoke test: first N rows of each split")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or ("features/handcrafted" if args.limit is None else "features/handcrafted_smoke")
    os.makedirs(out, exist_ok=True)

    names = hc.handcrafted_names(HANDCRAFTED_SIZE)
    if len(set(names)) != len(names):
        raise ValueError("handcrafted feature names are not unique")
    costs = {}
    for split in args.splits:
        df = data.load_split(split)
        if args.limit:
            df = df.head(args.limit).reset_index(drop=True)
        print(f"{split.upper()}: {len(df)} images")
        X, costs[split] = extract_split(df, split.upper())
        np.save(os.path.join(out, f"handcrafted_{split}.npy"), X)
        np.save(os.path.join(out, f"labels_{split}.npy"), df["label"].to_numpy())
        df.to_csv(os.path.join(out, f"rows_{split}.csv"), index=False)
        costs[split]["matrix_shape"] = list(X.shape)
        costs[split]["memory_bytes_float32"] = int(X.nbytes)

    with open(os.path.join(out, "feature_dictionary.json"), "w", encoding="utf-8") as f:
        json.dump(build_dictionary(names), f, indent=2)

    ranges, start = {}, 0
    for k in DESCRIPTOR_ORDER:
        n = sum(1 for nm in names if describe(nm)[0] == DESCRIPTOR_LABEL[k])
        ranges[DESCRIPTOR_LABEL[k]] = [start, start + n - 1]
        start += n
    meta = {
        "method": "Handcrafted (Method 1)",
        "preprocessing": HANDCRAFTED_PREPROCESSING,
        "resolution": [HANDCRAFTED_SIZE, HANDCRAFTED_SIZE],
        "n_features": len(names),
        "column_ranges_inclusive": ranges,
        "cost_per_split": costs,
        "timing_scope": "Per image: preprocessing (resize + median) and each descriptor, measured with "
                        "time.perf_counter, single process, batch 1. Excludes JPEG decoding; "
                        "wall_time_s_including_io includes it.",
        "hardware": {"platform": platform.platform(), "processor": platform.processor(),
                     "python": platform.python_version(), "numpy": np.__version__, "cpu_count": os.cpu_count()},
    }
    with open(os.path.join(out, "extraction_cost.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"saved to {out}; columns: {ranges}")


if __name__ == "__main__":
    main()
