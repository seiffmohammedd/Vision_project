"""Frozen Milestone 1 settings, shared by every final script.

Everything here was chosen on VAL (see README sections 5-7). Change nothing after TEST has been opened.
"""
import os

SEED = 42
N_CLASSES = 37

# Method 1: preprocessing chosen on VAL (README section 5, "Additional preprocessing experiment")
HANDCRAFTED_SIZE = 64
HANDCRAFTED_FILTER = "median"
HANDCRAFTED_KSIZE = 3
HANDCRAFTED_PREPROCESSING = (
    "RGB uint8 image resized to 64x64 (cv2.INTER_AREA), then our own 3x3 median filter applied to each "
    "RGB channel (edge padding). No equalisation, stretching or intensity normalisation."
)

# K-NN grid (brief, Milestone 1 section 7)
KNN_KS = (3, 5, 9, 15)
KNN_METRICS = ("euclidean", "cosine")

# Feature caches: method key -> (folder under features/, file prefix)
FEATURE_ROOT = os.environ.get("PET_FEATURES", "features")
CACHES = {
    "handcrafted": ("handcrafted", "handcrafted"),
    "transformer": ("transformer", "transformer"),
    "bovw": ("bovw", "bovw"),
    "all": ("all", "all"),
}

# The nine feature sets of Table 1.2: name -> (cache, column group or None for every column of the cache).
# Column groups are recognised from the feature names by mrmr_select.feature_group.
FEATURE_SETS = {
    "Colour": ("handcrafted", "Colour"),
    "LBP": ("handcrafted", "LBP"),
    "GLCM": ("handcrafted", "GLCM"),
    "HOG": ("handcrafted", "HOG"),
    "Pooled HOG": ("handcrafted", "Pooled HOG"),
    "All handcrafted": ("handcrafted", None),
    "Backbone (Swin-Tiny)": ("transformer", None),
    "BoVW": ("bovw", None),
    "ALL": ("all", None),
}
