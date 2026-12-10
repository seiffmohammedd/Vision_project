"""Create the fixed TRAIN / VAL / TEST split for Oxford-IIIT Pet.

TEST  = official test set (annotations/test.txt).
TRAIN + VAL = official trainval set (annotations/trainval.txt), split per breed
(stratified) with a fixed seed. Output: three CSV index files.

Annotation line format:  <image_name> <class_id 1..37> <species 1=cat 2=dog> <breed_id>
"""
import argparse
import os
import numpy as np
import pandas as pd


def read_list(path):
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip() or line.startswith('#'):
                continue
            name, cls, species, _ = line.split()
            rows.append((name, int(cls) - 1, int(species)))   # label 0..36
    df = pd.DataFrame(rows, columns=['image_name', 'label', 'species'])
    # breed name = image name without the trailing _<number>
    df['breed'] = df['image_name'].str.rsplit('_', n=1).str[0]
    return df


def stratified_split(df, val_frac, seed):
    rng = np.random.default_rng(seed)
    val_idx = []
    for _, g in df.groupby('label'):
        idx = g.index.to_numpy().copy()
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_frac))
        val_idx.extend(idx[:n_val])
    is_val = df.index.isin(val_idx)
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/oxford-iiit-pet')
    ap.add_argument('--out', default='splits')
    ap.add_argument('--val-frac', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()

    ann = os.path.join(a.data, 'annotations')
    trainval = read_list(os.path.join(ann, 'trainval.txt'))
    test = read_list(os.path.join(ann, 'test.txt'))
    train, val = stratified_split(trainval, a.val_frac, a.seed)

    os.makedirs(a.out, exist_ok=True)
    for name, df in (('train', train), ('val', val), ('test', test)):
        df.to_csv(os.path.join(a.out, f'{name}.csv'), index=False)

    # sanity checks: no overlap, every breed in every split
    assert not set(train.image_name) & set(val.image_name)
    assert not set(trainval.image_name) & set(test.image_name)
    print(f'TRAIN {len(train)}  VAL {len(val)}  TEST {len(test)}  (total {len(train)+len(val)+len(test)})')
    print('breeds in TRAIN/VAL/TEST:', train.label.nunique(), val.label.nunique(), test.label.nunique())
    print(f'seed={a.seed}  val_frac={a.val_frac}')


if __name__ == '__main__':
    main()
