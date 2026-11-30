
import numpy as np

from color import color_features, color_names
from lbp import lbp_features, lbp_names
from glcm import glcm_features, glcm_names

from hog import hog, hog_names
from hog import pooled_hog, pooled_hog_names


# Settings selected using VAL experiments

COLOR_BINS = 8

LBP_RADIUS = 1
LBP_NEIGHBORS = 16
LBP_GRID = 4

GLCM_LEVELS = 16
GLCM_DISTANCES = (1, 2, 3)
GLCM_ANGLES = (0, 45, 90, 135)


def extract_feature_sets(img):
    """Extract every handcrafted descriptor."""

    features = {

        "color": color_features(
            img,
            bins=COLOR_BINS
        ),

        "lbp": lbp_features(
            img,
            radius=LBP_RADIUS,
            neighbors=LBP_NEIGHBORS,
            grid=LBP_GRID
        ),

        "glcm": glcm_features(
            img,
            levels=GLCM_LEVELS,
            distances=GLCM_DISTANCES,
            angles=GLCM_ANGLES
        ),

        "hog": hog(
            img,
            cell=8,
            block=2,
            nbins=9
        ),

        "pooled_hog": pooled_hog(
            img,
            cell=8,
            nbins=9,
            grid=4
        )
    }

    return features


def handcrafted_features(img):
    """Combine all handcrafted features."""

    features = extract_feature_sets(img)

    return np.concatenate([
        features["color"],
        features["lbp"],
        features["glcm"],
        features["hog"],
        features["pooled_hog"]
    ]).astype(np.float32)


def handcrafted_names(size=64):
    """Return names matching the feature vector."""

    return (

        color_names(
            bins=COLOR_BINS
        )

        + lbp_names(
            neighbors=LBP_NEIGHBORS,
            grid=LBP_GRID
        )

        + glcm_names(
            distances=GLCM_DISTANCES,
            angles=GLCM_ANGLES
        )

        + hog_names(
            size,
            cell=8,
            block=2,
            nbins=9
        )

        + pooled_hog_names(
            nbins=9,
            grid=4
        )
    )


if __name__ == "__main__":

    from data import read_rgb
    from preprocess import preprocess

    original = read_rgb("Abyssinian_1")

    img = preprocess(original, size=64)

    features = extract_feature_sets(img)

    print("Image shape:", img.shape)

    for name, vector in features.items():
        print(name, ":", len(vector), "features")

    combined = handcrafted_features(img)
    names = handcrafted_names(64)

    print("--------------------------")
    print("Combined features:", combined.shape)
    print("Feature names:", len(names))
    print("Feature type:", combined.dtype)

    assert len(combined) == len(names)

    print("Tuned descriptors connected successfully!")
