"""Figures for the preprocessing section: example images and their histograms before and after each step.

Run from the project folder:
    python src/make_preprocessing_figures.py

Writes three figures into results/:
    fig_pre_filters.png   original vs mean / Gaussian / median (5x5)
    fig_pre_contrast.png  original vs histogram equalisation / contrast stretching / intensity normalisation
    fig_pre_resize.png    128x128 vs 96x96 vs 64x64

Under every image the brightness (V channel) histogram is drawn: grey = original, colour = after the step.
Only TRAIN images are used as examples (one cat and two dogs, fixed so the figure is reproducible).
"""
import argparse
import os
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data
import preprocess as pp


def brightness_hist(img):
    v = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 2]
    h = pp.histogram(v).astype(float)
    return h / h.sum()


def pick_examples(n_dogs=2):
    """One cat and n_dogs dogs from TRAIN, different breeds, fixed random seed."""
    df = data.load_split('train')
    rng = np.random.default_rng(3)
    chosen = []
    for species, count in ((1, 1), (2, n_dogs)):
        sub = df[df.species == species]
        for label in rng.choice(sub.label.unique(), size=count, replace=False):
            chosen.append(sub[sub.label == label].sample(n=1, random_state=int(label)).iloc[0])
    return chosen


def make_figure(examples, steps, path, title):
    """steps: list of (name, function image -> image). The first step should be the 'original'."""
    n_ex, n_st = len(examples), len(steps)
    fig, axes = plt.subplots(2 * n_ex, n_st, figsize=(2.6 * n_st, 2.5 * n_ex * 1.55))
    for e, row in enumerate(examples):
        base = pp.resize(data.read_rgb(row.image_name), 128)
        ref_hist = brightness_hist(steps[0][1](base))
        for s, (name, fn) in enumerate(steps):
            out = fn(base)
            ai, ah = axes[2 * e, s], axes[2 * e + 1, s]
            ai.imshow(out, interpolation='nearest')
            ai.set_xticks([]); ai.set_yticks([])
            if e == 0:
                ai.set_title(name, fontsize=10)
            if s == 0:
                ai.set_ylabel(row.breed.replace('_', ' '), fontsize=9)
            h = brightness_hist(out)
            ah.fill_between(range(256), ref_hist, color='0.8', label='original')
            if s > 0:
                ah.plot(h, color='#c33', lw=1, label='after')
            ah.set_xlim(0, 255); ah.set_yticks([])
            ah.tick_params(labelsize=7)
            if e == 0 and s == 1:
                ah.legend(fontsize=7, loc='upper right')
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ex = pick_examples()
    print('example images:', [r.image_name for r in ex])

    ident = ('original (128x128)', lambda im: im)
    make_figure(ex, [ident,
                     ('mean 5x5', lambda im: pp.mean_filter(im, 5)),
                     ('Gaussian 5x5', lambda im: pp.gaussian_filter(im, 5)),
                     ('median 5x5', lambda im: pp.median_filter(im, 5))],
                os.path.join(a.out, 'fig_pre_filters.png'), 'Filtering: images and brightness histograms')
    make_figure(ex, [ident,
                     ('histogram equalisation', pp.equalize_hist),
                     ('contrast stretching', pp.contrast_stretch),
                     ('intensity normalisation', pp.normalize_intensity)],
                os.path.join(a.out, 'fig_pre_contrast.png'), 'Contrast and normalisation: images and brightness histograms')
    # resizing: shown on the same 128-pixel canvas (nearest-neighbour) so the loss of detail is visible
    def small(size):
        return lambda im: cv2.resize(pp.resize(im, size), (128, 128), interpolation=cv2.INTER_NEAREST)
    make_figure(ex, [ident, ('96x96', small(96)), ('64x64', small(64))],
                os.path.join(a.out, 'fig_pre_resize.png'), 'Resizing (smaller images enlarged to the same display size)')
    print('Saved fig_pre_filters.png, fig_pre_contrast.png, fig_pre_resize.png in', a.out)


if __name__ == '__main__':
    main()
