"""Table 1.1: effect of each preprocessing step on HOG features and 1-NN accuracy (VAL only).

Run from the project folder:
    python src/run_table_1_1.py            # all VAL/TRAIN images (about 10-20 minutes)
    python src/run_table_1_1.py --limit 300  # quick test with 300 train + 300 val images

Rules followed: ONE step changes at a time, descriptor (HOG 8/2/9) and classifier (1-NN) stay fixed,
features are standardised with TRAIN statistics, TEST is never touched.
Outputs: results/table_1_1.csv and results/fig_preprocessing_val_acc.png
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data
import hog
import knn
import metrics
import preprocess as pp

N_CLASSES = 37
HOG_CELL, HOG_BLOCK, HOG_BINS = 8, 2, 9

# name -> arguments of preprocess(); the first row is the baseline (resize only)
CONFIGS = [
    ('baseline (128, no step)', dict(size=128)),
    ('mean filter 3x3',         dict(size=128, filt='mean', ksize=3)),
    ('mean filter 5x5',         dict(size=128, filt='mean', ksize=5)),
    ('gaussian filter 3x3',     dict(size=128, filt='gaussian', ksize=3)),
    ('gaussian filter 5x5',     dict(size=128, filt='gaussian', ksize=5)),
    ('median filter 3x3',       dict(size=128, filt='median', ksize=3)),
    ('median filter 5x5',       dict(size=128, filt='median', ksize=5)),
    ('histogram equalisation',  dict(size=128, contrast='equalize')),
    ('contrast stretching',     dict(size=128, contrast='stretch')),
    ('intensity normalisation', dict(size=128, normalize=True)),
    ('resize 96x96',            dict(size=96)),
    ('resize 64x64',            dict(size=64)),
]


def extract(names, cfg):
    """HOG features for a list of images. Returns (matrix, milliseconds per image for preprocessing + HOG)."""
    feats, spent = [], 0.0
    for n in names:
        img = data.read_rgb(n)                      # reading the file is not timed
        t = time.perf_counter()
        img = pp.preprocess(img, **cfg)
        feats.append(hog.hog(img, HOG_CELL, HOG_BLOCK, HOG_BINS))
        spent += time.perf_counter() - t
    return np.stack(feats), spent / len(names) * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=None, help='use only this many train and val images (quick test)')
    ap.add_argument('--out', default='results')
    a = ap.parse_args()

    train, val = data.load_split('train'), data.load_split('val')
    if a.limit:
        train = train.sample(n=min(a.limit, len(train)), random_state=0)
        val = val.sample(n=min(a.limit, len(val)), random_state=0)
    ytr, yva = train.label.to_numpy(), val.label.to_numpy()
    print(f'TRAIN {len(train)}  VAL {len(val)}  (TEST is not used)\n')

    os.makedirs(a.out, exist_ok=True)
    rows = []
    for name, cfg in CONFIGS:
        t0 = time.perf_counter()
        Xtr, ms_tr = extract(train.image_name, cfg)
        Xva, ms_va = extract(val.image_name, cfg)
        sc = knn.Standardizer().fit(Xtr)                                # TRAIN statistics only
        pred = knn.one_nn_predict(sc.transform(Xtr), ytr, sc.transform(Xva))
        rows.append({'step': name, 'val_acc': round(metrics.accuracy(yva, pred), 4),
                     'val_macro_f1': round(metrics.macro_f1(yva, pred, N_CLASSES), 4),
                     'n_features': Xtr.shape[1],
                     'ms_per_image': round((ms_tr + ms_va) / 2, 2)})
        pd.DataFrame(rows).to_csv(os.path.join(a.out, 'table_1_1.csv'), index=False)    # saved after every step
        r = rows[-1]
        print(f"{name:26s} VAL acc {r['val_acc']:.4f}  F1 {r['val_macro_f1']:.4f}  features {r['n_features']:5d}  "
              f"{r['ms_per_image']:6.2f} ms/img   ({time.perf_counter() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    best = df.loc[df.val_acc.idxmax()]
    print(f"\nBest on VAL: {best.step}  ({best.val_acc:.4f})")

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(df.step[::-1], df.val_acc[::-1], color=['#c44' if s == best.step else '#58a' for s in df.step[::-1]])
    ax.axvline(df.val_acc.iloc[0], color='k', ls='--', lw=1, label='baseline')
    ax.set_xlabel('1-NN VAL accuracy (HOG features)')
    ax.set_xlim(max(0, df.val_acc.min() - 0.03), df.val_acc.max() + 0.02)
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'fig_preprocessing_val_acc.png'), dpi=150)
    print('Saved results/table_1_1.csv and results/fig_preprocessing_val_acc.png')


if __name__ == '__main__':
    main()