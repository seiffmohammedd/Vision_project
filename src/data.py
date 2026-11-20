"""Shared data access for the whole team.

Everyone loads images through this file, so everyone uses the same fixed split.
Folder layout expected (change with the PET_DATA / PET_SPLITS environment variables):

    data/oxford-iiit-pet/images/<name>.jpg
    data/oxford-iiit-pet/annotations/trimaps/<name>.png
    splits/{train,val,test}.csv
"""
import os
import cv2
import numpy as np
import pandas as pd

DATA_ROOT = os.environ.get('PET_DATA', 'data/oxford-iiit-pet')
SPLIT_DIR = os.environ.get('PET_SPLITS', 'splits')


def load_split(name):
    """name: 'train', 'val' or 'test'. Returns a DataFrame with image_name, label (0-36), species, breed."""
    assert name in ('train', 'val', 'test'), name
    return pd.read_csv(os.path.join(SPLIT_DIR, f'{name}.csv'))


def read_rgb(image_name):
    """Read one image as an RGB uint8 array (H, W, 3)."""
    path = os.path.join(DATA_ROOT, 'images', image_name + '.jpg')
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_trimap(image_name):
    """Trimap mask (H, W): 1 = pet, 2 = background, 3 = border."""
    path = os.path.join(DATA_ROOT, 'annotations', 'trimaps', image_name + '.png')
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    return m


def load_array(name, size=None):
    """Load a whole split into memory.

    size=None keeps the original sizes (returns a list of arrays);
    size=128 resizes every image to 128x128 (returns one array (N, 128, 128, 3)).
    Returns (images, labels).
    """
    df = load_split(name)
    imgs = []
    for n in df.image_name:
        img = read_rgb(n)
        if size is not None:
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        imgs.append(img)
    y = df.label.to_numpy()
    return (np.stack(imgs) if size is not None else imgs), y
