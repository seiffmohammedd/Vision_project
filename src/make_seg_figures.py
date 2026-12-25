"""Figures of the semantic segmentation part, drawn from the saved results (no training, no scoring).

    python src/make_seg_figures.py      # after run_semantic_segmentation.py and its --final-test stage

Writes to results/semantic_segmentation/: fig_architecture.png, fig_training_curves.png, fig_val_vs_settings.png,
fig_confusion.png, fig_predictions_random.png and fig_predictions_worst.png (the last two need the TEST stage).
"""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402

from m1_config import SEED  # noqa: E402
from run_semantic_segmentation import OUT_DIR  # noqa: E402
from seg_data import SEG_CLASSES, load_seg_arrays  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, GREY, GRID = "#191919", "#666666", "#e7e7e7"
CLASS_COLOURS = [BLUE, "#e7e7e7", ORANGE]  # pet, background, border
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#338ced", "#0e3d7e"])

plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY,
                     "ytick.color": GREY, "axes.edgecolor": "#c2c2c2", "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})


def save(fig, name):
    fig.savefig(os.path.join(OUT_DIR, name), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def label(lr, epochs):
    return f"lr {lr:g}, {int(epochs)} epochs"


def training_curves():
    runs = [pd.read_csv(p) for p in glob.glob(os.path.join(OUT_DIR, "history", "*.csv"))]
    runs.sort(key=lambda h: (h.epoch_budget[0], h.learning_rate[0]))
    fig, axes = plt.subplots(2, len(runs), figsize=(3 * len(runs), 5.2), sharey="row", squeeze=False)
    for col, h in zip(axes.T, runs):
        best = h.loc[h.val_mean_iou.idxmax()]
        for ax, train, val in ((col[0], "train_loss", "val_loss"), (col[1], "train_mean_iou", "val_mean_iou")):
            ax.plot(h.epoch, h[train], color=BLUE, lw=2, label="TRAIN (augmented)")
            ax.plot(h.epoch, h[val], color=ORANGE, lw=2, ls="--", label="VAL")
            ax.plot(best.epoch, best[val], "o", ms=8, color=ORANGE, mec="white", mew=2, label="best VAL epoch")
            ax.grid(axis="y", color=GRID)
            ax.xaxis.get_major_locator().set_params(integer=True)
        col[0].set_title(label(h.learning_rate[0], h.epoch_budget[0]))
        col[1].set_xlabel("epoch")
        col[1].annotate(f"{best.val_mean_iou:.3f}", (best.epoch, best.val_mean_iou), xytext=(0, -16),
                        textcoords="offset points", ha="center")
    axes[0, 0].set_ylabel("pixel cross-entropy")
    axes[1, 0].set_ylabel("mean IoU")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    save(fig, "fig_training_curves.png")


def val_vs_settings():
    t = pd.read_csv(os.path.join(OUT_DIR, "table_2_2_val_trials.csv"))
    short = t[t.epoch_budget == t.epoch_budget.min()].sort_values("learning_rate")
    best_lr = t.loc[t.epoch_budget.idxmax(), "learning_rate"]
    budget = t[t.learning_rate == best_lr].sort_values("epoch_budget")
    panels = [(short, "learning_rate", "learning rate (log scale)", f"{int(t.epoch_budget.min())} epochs each"),
              (budget, "epoch_budget", "epoch budget", f"learning rate {best_lr:g}"),
              (t, "training_minutes", "training time (minutes)", "every setting: mean IoU against cost")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, (d, x, xlabel, title) in zip(axes, panels):
        ax.plot(d[x], d.val_mean_iou, "o", ls="none" if x == "training_minutes" else "-", color=BLUE, lw=2, ms=8)
        for k, (_, r) in enumerate(d.sort_values("val_mean_iou").iterrows()):
            if x == "training_minutes":  # settings with the same cost: labels alternate right and left
                side = 1 if k % 2 == 0 else -1
                ax.annotate(f"lr {r.learning_rate:g}: {r.val_mean_iou:.3f}", (r[x], r.val_mean_iou), va="center",
                            xytext=(8 * side, 0), textcoords="offset points", ha="left" if side > 0 else "right")
            else:
                edge = -12 if r[x] == d[x].min() else 12 if r[x] == d[x].max() else 0  # keeps text off the line
                ax.annotate(f"{r.val_mean_iou:.3f}", (r[x], r.val_mean_iou), xytext=(edge, 9),
                            textcoords="offset points", ha="center")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", color=GRID)
        ax.margins(x=1.5 if x == "training_minutes" else 0.15, y=0.3)
    axes[0].set_xscale("log")
    axes[0].set_xticks(short.learning_rate, [f"{v:g}" for v in short.learning_rate])
    axes[0].minorticks_off()
    axes[1].set_xticks(budget.epoch_budget)
    axes[0].set_ylabel("VAL mean IoU")
    fig.tight_layout()
    save(fig, "fig_val_vs_settings.png")


def confusion():
    found = [(s, os.path.join(OUT_DIR, f"confusion_{s}.csv")) for s in ("val", "test")]
    found = [(s, np.loadtxt(p, delimiter=",")) for s, p in found if os.path.exists(p)]
    fig, axes = plt.subplots(1, len(found), figsize=(4 * len(found), 3.8), squeeze=False)
    for ax, (split, cm) in zip(axes[0], found):
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=SEQUENTIAL, vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(share):
            ax.text(j, i, f"{100 * v:.1f}%", ha="center", va="center", color="white" if v > 0.5 else INK)
        ax.set_xticks(range(3), SEG_CLASSES)
        ax.set_yticks(range(3), SEG_CLASSES)
        ax.set_xlabel("predicted class")
        ax.set_ylabel("true class")
        ax.set_title(f"{split.upper()}: share of each true class")
        ax.spines[:].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_confusion.png")


def prediction_grid(rows, names, images, masks, pred, iou, file, title):
    cmap = ListedColormap(CLASS_COLOURS)
    fig, axes = plt.subplots(len(rows), 4, figsize=(8, 2.1 * len(rows)))
    for r, (axs, i) in enumerate(zip(axes, rows)):
        axs[0].imshow(images[i])
        axs[1].imshow(masks[i], cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        axs[2].imshow(pred[i], cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        axs[3].imshow(masks[i] != pred[i], cmap=ListedColormap(["#ffffff", INK]), vmin=0, vmax=1,
                      interpolation="nearest")
        axs[0].set_ylabel(f"{names[i]}\npet IoU {iou[i]:.2f}", fontsize=7, color=INK)
        for ax, head in zip(axs, ("image", "ground truth", "prediction", "wrong pixels (black)")):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(True)
            if r == 0:
                ax.set_title(head)
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(CLASS_COLOURS, SEG_CLASSES)], loc="lower center",
               ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(title)
    fig.tight_layout()
    save(fig, file)


def predictions():
    path = os.path.join(OUT_DIR, "test_predictions_256.npz")
    if not os.path.exists(path):
        print("predictions skipped: the TEST stage has not run")
        return
    names, images, masks = load_seg_arrays("test")
    stored = np.load(path)
    assert np.array_equal(stored["names"], names)
    pred = stored["masks"]
    iou = pd.read_csv(os.path.join(OUT_DIR, "test_pet_iou_per_image.csv")).pet_iou.to_numpy()
    rng = np.random.default_rng(SEED)
    prediction_grid(np.sort(rng.choice(len(names), 6, replace=False)), names, images, masks, pred, iou,
                    "fig_predictions_random.png", "Six random TEST images (seed 42)")
    prediction_grid(np.argsort(iou)[:6], names, images, masks, pred, iou, "fig_predictions_worst.png",
                    "The six TEST images with the lowest pet IoU")


def architecture():
    """Block diagram: pretrained encoder on the left, new decoder on the right, skip connections across."""
    enc = [("input", "3 × 256 × 256"), ("stem: conv 7×7, stride 2", "64 × 128 × 128"),
           ("max pool + layer1 (3 blocks)", "64 × 64 × 64"), ("layer2 (4 blocks)", "128 × 32 × 32"),
           ("layer3 (6 blocks)", "256 × 16 × 16"), ("layer4 (3 blocks), bottleneck", "512 × 8 × 8")]
    dec = [("d1: up ×2, 2 conv; 1×1 conv head", "32 × 256 × 256 → 3 × 256 × 256"), ("d2: up ×2, concat, 2 conv", "64 × 128 × 128"),
           ("d3: up ×2, concat, 2 conv", "64 × 64 × 64"), ("d4: up ×2, concat, 2 conv", "128 × 32 × 32"),
           ("d5: up ×2, concat, 2 conv", "256 × 16 × 16")]
    fig, ax = plt.subplots(figsize=(9, 6))
    w, h = 3.4, 0.62

    def box(x, y, text, size, colour):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=colour + "22",
                                    ec=colour, lw=1.5))
        ax.text(x + w / 2, y + h * 0.66, text, ha="center", va="center")
        ax.text(x + w / 2, y + h * 0.28, size, ha="center", va="center", color=GREY, fontsize=8)

    arrow = dict(arrowstyle="-|>", color=GREY, lw=1.3, shrinkA=0, shrinkB=0)
    for i, (text, size) in enumerate(enc):
        box(0, -i, text, size, "#888888" if i == 0 else BLUE)
        if i:
            ax.annotate("", (w / 2, -i + h + 0.03), (w / 2, -i + 1 - 0.03), arrowprops=arrow)
    x2 = 5.2
    for i, (text, size) in enumerate(dec):
        box(x2, -i, text, size, ORANGE)
        if i < len(dec) - 1:
            ax.annotate("", (x2 + w / 2, -i - 0.03), (x2 + w / 2, -i - 1 + h + 0.03), arrowprops=arrow)
        if i:
            ax.annotate("", (x2 - 0.05, -i + h / 2), (w + 0.05, -i + h / 2),
                        arrowprops={**arrow, "linestyle": "--"})
            ax.text((w + x2) / 2, -i + h / 2 + 0.08, "skip", ha="center", color=GREY, fontsize=8)
    ax.plot([w + 0.05, x2 + w / 2], [-5 + h / 2] * 2, color=GREY, lw=1.3)
    ax.annotate("", (x2 + w / 2, -4 - 0.03), (x2 + w / 2, -5 + h / 2), arrowprops=arrow)
    ax.legend(handles=[Patch(fc=BLUE + "22", ec=BLUE, label="ResNet-34 encoder: ImageNet weights, fine-tuned (21.28 M)"),
                       Patch(fc=ORANGE + "22", ec=ORANGE, label="decoder and head: new, trained from scratch (3.24 M)")],
              loc="upper center", bbox_to_anchor=(0.5, 0.02), frameon=False, ncol=1)
    ax.set_xlim(-0.1, x2 + w + 0.1)
    ax.set_ylim(-5.3, 0.8)
    ax.axis("off")
    ax.set_title("U-Net with a ResNet-34 encoder (24.52 M parameters); sizes are channels × height × width")
    save(fig, "fig_architecture.png")


if __name__ == "__main__":
    architecture()
    training_curves()
    val_vs_settings()
    confusion()
    predictions()
