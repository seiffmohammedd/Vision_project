"""Milestone 1 descriptor figures with the FINAL settings (64x64 + median 3x3, selected descriptor parameters).

The older figure scripts (make_color_figures.py, make_lbp_figures.py, make_glcm_figures.py) predate the
final choice (they use 64x64 without the median filter and 16 colour bins). This script draws the
required figures again with exactly the settings used in the final cache:

    results/figures/fig_descriptors_by_breed.png  colour (RGB + hue) histograms, global LBP histogram and
                                                  GLCM statistics for four TRAIN images of different breeds
    results/figures/glcm_stats_by_breed.csv       the GLCM statistics shown in that figure
    results/figures/fig_hog_lbp_keypoints.png     example images with HOG glyphs, the uniform-LBP code map
                                                  and SIFT keypoints (BoVW input)

Only TRAIN images are used. Usage (repository root):  python src/make_m1_figures.py
"""
import argparse
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
import handcrafted as hc  # noqa: E402
from bovw import extract_sift_descriptors  # noqa: E402
from extract_handcrafted import preprocess_final  # noqa: E402
from glcm import compute_glcm, glcm_statistics, quantize_image  # noqa: E402
from hog import cell_histograms  # noqa: E402
from lbp import lbp_histogram, uniform_lbp  # noqa: E402

GLCM_STATS = ["contrast", "homogeneity", "energy", "correlation", "entropy"]


def pick_examples(n=4, seed=7):
    """Two cats and two dogs of different breeds from TRAIN (fixed seed -> reproducible)."""
    df = data.load_split("train")
    rng = np.random.default_rng(seed)
    out = []
    for species in (1, 1, 2, 2)[:n]:
        breeds = sorted(set(df[df.species == species].breed) - {r.breed for r in out})
        b = breeds[rng.integers(len(breeds))]
        rows = df[df.breed == b]
        out.append(rows.iloc[rng.integers(len(rows))])
    return out


def hog_glyphs(img, cell=8, nbins=9, scale=4):
    """Draw each cell's orientation histogram as lines (perpendicular to the gradient = edge direction)."""
    h = cell_histograms(img, cell, nbins)
    cr, cc, _ = h.shape
    canvas = np.zeros((cr * cell * scale, cc * cell * scale), np.float32)
    half = cell * scale / 2 - 1
    hmax = h.max() + 1e-8
    for i in range(cr):
        for j in range(cc):
            cy, cx = (i + 0.5) * cell * scale, (j + 0.5) * cell * scale
            for b in range(nbins):
                theta = np.deg2rad((b + 0.5) * 180 / nbins) + np.pi / 2
                dx, dy = half * np.cos(theta), half * np.sin(theta)
                p1 = (int(round(cx - dx)), int(round(cy - dy)))
                p2 = (int(round(cx + dx)), int(round(cy + dy)))
                cv2.line(canvas, p1, p2, float(h[i, j, b] / hmax), 1, cv2.LINE_AA)
    return canvas


def glcm_mean_stats(img, distance=1):
    """GLCM statistics at one distance, averaged over the four selected angles."""
    g = quantize_image(img, hc.GLCM_LEVELS)
    vals = np.array([glcm_statistics(compute_glcm(g, distance, a, hc.GLCM_LEVELS)) for a in hc.GLCM_ANGLES])
    return vals.mean(axis=0)


def fig_descriptors(examples, path, csv_path):
    fig, axes = plt.subplots(len(examples), 5, figsize=(22, 4 * len(examples)))
    stats_rows = []
    for row, ex in zip(axes, examples):
        x = preprocess_final(data.read_rgb(ex.image_name))
        row[0].imshow(x)
        row[0].set_title(f"{ex.breed}\n{ex.image_name} (64x64, median 3x3)", fontsize=9)
        row[0].axis("off")
        centers = (np.arange(hc.COLOR_BINS) + 0.5) * 256 / hc.COLOR_BINS
        for c, col in enumerate("rgb"):
            hist, _ = np.histogram(x[..., c], bins=hc.COLOR_BINS, range=(0, 256))
            row[1].plot(centers, hist / hist.sum(), color=col, marker="o")
        row[1].set_title(f"RGB histograms ({hc.COLOR_BINS} bins)", fontsize=9)
        hue = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)[..., 0]
        hh, _ = np.histogram(hue, bins=hc.COLOR_BINS, range=(0, 180))
        row[2].bar(np.arange(hc.COLOR_BINS), hh / hh.sum(),
                   color=[plt.cm.hsv((b + 0.5) / hc.COLOR_BINS) for b in range(hc.COLOR_BINS)])
        row[2].set_title(f"Hue histogram ({hc.COLOR_BINS} bins)", fontsize=9)
        codes = uniform_lbp(x, radius=hc.LBP_RADIUS, neighbors=hc.LBP_NEIGHBORS)
        row[3].bar(np.arange(hc.LBP_NEIGHBORS + 2), lbp_histogram(codes, hc.LBP_NEIGHBORS), color="slategray")
        row[3].set_title(f"Global uniform LBP (R={hc.LBP_RADIUS}, P={hc.LBP_NEIGHBORS}); last bin = non-uniform",
                         fontsize=9)
        s = glcm_mean_stats(x)
        row[4].bar(GLCM_STATS, s, color="teal")
        row[4].set_yscale("symlog", linthresh=0.1)
        row[4].tick_params(axis="x", labelsize=8)
        row[4].set_title("GLCM statistics (d=1, mean of 4 angles)", fontsize=9)
        stats_rows.append({"image_name": ex.image_name, "breed": ex.breed, **dict(zip(GLCM_STATS, s))})
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    pd.DataFrame(stats_rows).to_csv(csv_path, index=False)


def fig_visualisations(examples, path):
    fig, axes = plt.subplots(len(examples), 4, figsize=(16, 4 * len(examples)))
    for row, ex in zip(axes, examples):
        rgb = data.read_rgb(ex.image_name)
        x = preprocess_final(rgb)
        row[0].imshow(x)
        row[0].set_title(f"{ex.breed} (64x64, median 3x3)", fontsize=9)
        row[1].imshow(hog_glyphs(x), cmap="gray")
        row[1].set_title("HOG cell histograms (8x8 cells, 9 bins)", fontsize=9)
        row[2].imshow(uniform_lbp(x, radius=hc.LBP_RADIUS, neighbors=hc.LBP_NEIGHBORS), cmap="nipy_spectral",
                      vmin=0, vmax=hc.LBP_NEIGHBORS + 1)
        row[2].set_title(f"Uniform LBP codes (0..{hc.LBP_NEIGHBORS + 1}), 4x4 grid", fontsize=9)
        for k in range(1, hc.LBP_GRID):
            pos = k * (x.shape[0] - 2 * hc.LBP_RADIUS) / hc.LBP_GRID - 0.5
            row[2].axhline(pos, color="w", lw=0.8)
            row[2].axvline(pos, color="w", lw=0.8)
        resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        kps, _ = extract_sift_descriptors(resized, image_size=None)
        vis = cv2.drawKeypoints(resized, kps, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        row[3].imshow(vis)
        row[3].set_title(f"SIFT keypoints on 224x224 ({len(kps)})", fontsize=9)
        for a in row:
            a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="results/figures")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ex = pick_examples()
    fig_descriptors(ex, os.path.join(args.out, "fig_descriptors_by_breed.png"),
                    os.path.join(args.out, "glcm_stats_by_breed.csv"))
    fig_visualisations(ex, os.path.join(args.out, "fig_hog_lbp_keypoints.png"))
    print("examples:", [e.image_name for e in ex], "->", args.out)


if __name__ == "__main__":
    main()
