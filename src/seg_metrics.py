"""Pixel accuracy, per-class IoU and mean IoU, written from scratch.

All three come from one pixel confusion matrix summed over the whole split (rows = true class, columns =
predicted class), so every pixel counts once and large and small pets are not averaged separately.
"""
import numpy as np


def pixel_confusion(y_true, y_pred, n_classes=3):
    """Confusion matrix of two integer arrays of the same shape."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shapes differ: {y_true.shape} and {y_pred.shape}")
    idx = y_true.astype(np.int64).ravel() * n_classes + y_pred.astype(np.int64).ravel()
    return np.bincount(idx, minlength=n_classes ** 2).reshape(n_classes, n_classes)


def iou_per_class(cm):
    """TP / (TP + FP + FN) per class; NaN for a class that is neither present nor predicted."""
    cm = np.asarray(cm, dtype=float)
    tp = np.diag(cm)
    union = cm.sum(axis=0) + cm.sum(axis=1) - tp
    return np.divide(tp, union, out=np.full(len(tp), np.nan), where=union > 0)


def mean_iou(cm):
    return float(np.nanmean(iou_per_class(cm)))


def pixel_accuracy(cm):
    cm = np.asarray(cm, dtype=float)
    return float(np.trace(cm) / cm.sum())


def class_iou_per_image(y_true, y_pred, cls=0):
    """IoU of one class for every image of a batch (N, H, W). Used to compare with Mask R-CNN on TEST."""
    t, p = np.asarray(y_true) == cls, np.asarray(y_pred) == cls
    inter = (t & p).sum(axis=(1, 2)).astype(float)
    union = (t | p).sum(axis=(1, 2)).astype(float)
    return np.divide(inter, union, out=np.full(len(t), np.nan), where=union > 0)
