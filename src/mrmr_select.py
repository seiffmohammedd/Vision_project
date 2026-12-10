"""mRMR feature selection on ALL (Milestone 1, section 6 of the brief).

Library: `mrmr_selection` (pip distribution `mrmr-selection`, import name `mrmr`), function `mrmr_classif`.
Verified in the installed source of version 0.2.8 (mrmr/pandas.py and mrmr/main.py):

  * relevance  = ANOVA F-statistic between each feature and the class label (`relevance='f'`)
  * redundancy = absolute Pearson correlation with each already-selected feature, floored at 0.001
                 (`redundancy='c'`), averaged over the selected features (`denominator='mean'`)
  * combination = RATIO: score(f) = F(f) / mean_{s in S} |corr(f, s)|   (the "FCQ" variant), not a difference
  * greedy: the first feature is the one with the highest F; then, at every step, the one with the highest
    score is added. Features whose F is 0 or undefined (e.g. constant on TRAIN) are never selected.

Both measures are invariant to per-feature affine scaling, so the selector can be fed raw TRAIN values.
The selector only ever sees TRAIN features and TRAIN labels. The classifier is then given the ORIGINAL values
of the selected columns (not scores), standardised with TRAIN statistics as for every other feature set.
"""
import time

import numpy as np
import pandas as pd

from knn import Standardizer, knn_predict
from metrics import accuracy, macro_f1

RELEVANCE = "f"
REDUNDANCY = "c"
DENOMINATOR = "mean"


def mrmr_info():
    """Package, version and the measures actually used (for the report and the metadata file)."""
    import mrmr
    try:
        from importlib.metadata import version
        pkg_version = version("mrmr-selection")
    except Exception:  # pragma: no cover - fallback if installed without metadata
        pkg_version = getattr(mrmr, "__version__", "unknown")
    return {
        "package": "mrmr-selection (import mrmr)",
        "function": "mrmr.mrmr_classif",
        "version": pkg_version,
        "relevance": "ANOVA F-statistic between feature and class label (relevance='f')",
        "redundancy": "mean absolute Pearson correlation with the already-selected features, floored at 0.001 "
                      "(redundancy='c', denominator='mean')",
        "combination": "ratio: relevance / redundancy (FCQ), not a difference",
        "fitted_on": "TRAIN features and TRAIN labels only",
    }


def select_mrmr(X_train, y_train, feature_names, k, n_jobs=-1, show_progress=False):
    """Run mrmr_classif on TRAIN and return (selected column indices in selection order, seconds).

    X_train: (n_train, n_features) raw values; y_train: (n_train,) labels; feature_names: unique column names.
    """
    from mrmr import mrmr_classif

    feature_names = list(feature_names)
    if len(set(feature_names)) != len(feature_names):
        raise ValueError("feature names must be unique")
    if np.asarray(X_train).shape[1] != len(feature_names):
        raise ValueError("one name per column is required")
    X = pd.DataFrame(np.asarray(X_train, dtype=np.float64), columns=feature_names)
    y = pd.Series(np.asarray(y_train))
    t0 = time.perf_counter()
    selected = mrmr_classif(X=X, y=y, K=int(k), relevance=RELEVANCE, redundancy=REDUNDANCY,
                            denominator=DENOMINATOR, n_jobs=n_jobs, show_progress=show_progress)
    seconds = time.perf_counter() - t0
    pos = {n: i for i, n in enumerate(feature_names)}
    return [pos[n] for n in selected], seconds


def relevance_scores(X_train, y_train):
    """ANOVA F-statistic of every column on TRAIN (the relevance mrmr_classif uses), for interpretation."""
    from sklearn.feature_selection import f_classif
    F, _ = f_classif(np.asarray(X_train, dtype=np.float64), np.asarray(y_train))
    return np.nan_to_num(F, nan=0.0)


def evaluate_subset(X_train, y_train, X_query, y_query, columns, k_nn, metric, n_classes):
    """K-NN on the original values of `columns`, standardised with TRAIN statistics.

    Returns dict with acc, macro_f1, predictions and prediction ms/image."""
    columns = np.asarray(columns, dtype=int)
    scaler = Standardizer().fit(X_train[:, columns])
    Xtr = scaler.transform(X_train[:, columns])
    Xq = scaler.transform(X_query[:, columns])
    t0 = time.perf_counter()
    pred = knn_predict(Xtr, y_train, Xq, k=k_nn, metric=metric, n_classes=n_classes)
    ms = (time.perf_counter() - t0) * 1000.0 / max(len(Xq), 1)
    return {"acc": accuracy(y_query, pred), "macro_f1": macro_f1(y_query, pred, n_classes),
            "pred": pred, "pred_ms_per_image": ms}


def choose_k(rows, key="val_acc"):
    """Pick the number of features on VAL: highest VAL accuracy; ties -> the smaller k (cheaper)."""
    return max(rows, key=lambda r: (r[key], -r["k"]))["k"]


def feature_group(entry):
    """Coarse group of an ALL column for the per-method breakdown: Colour/LBP/GLCM/HOG/Pooled HOG/Swin-Tiny/BoVW."""
    name = entry["name"]
    if name.startswith("swin_t_"):
        return "Swin-Tiny"
    if name.startswith("bovw_"):
        return "BoVW"
    if name.startswith("pooledhog_"):
        return "Pooled HOG"
    if name.startswith("hog_"):
        return "HOG"
    if name.startswith("LBP_"):
        return "LBP"
    if name.startswith("GLCM_"):
        return "GLCM"
    if entry.get("source") == "handcrafted" or entry.get("method", "").lower().startswith("handcrafted"):
        return "Colour"
    return entry.get("descriptor") or entry.get("method", "unknown")


def method_of(entry):
    """Method of an ALL column: Handcrafted, Transformer or BoVW."""
    g = feature_group(entry)
    if g == "Swin-Tiny":
        return "Transformer"
    if g == "BoVW":
        return "BoVW"
    if g in ("Colour", "LBP", "GLCM", "HOG", "Pooled HOG"):
        return "Handcrafted"
    return entry.get("method", "unknown")


def count_by(columns, dictionary, fn):
    counts = {}
    for c in columns:
        key = fn(dictionary[int(c)])
        counts[key] = counts.get(key, 0) + 1
    return counts
