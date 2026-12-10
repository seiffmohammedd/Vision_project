"""Preprocessing steps for Milestone 1, written from scratch.

Allowed library help (per the brief): reading/resizing images, convolution (cv2.filter2D),
histogram counting (np.bincount) and colour conversion (RGB <-> HSV / grey).
Everything else (kernels, median, equalisation, stretching, normalisation) is our own code.

All functions take and return uint8 images: grey (H, W) or RGB (H, W, 3).
Contrast / normalisation steps work on the V (brightness) channel of HSV so colours are kept.
"""
import cv2
import numpy as np


# ------------------------------------------------------------------ filtering
def mean_kernel(k):
    return np.full((k, k), 1.0 / (k * k), dtype=np.float32)


def gaussian_kernel(k, sigma=None):
    """k x k Gaussian kernel (k odd). Default sigma follows the usual rule sigma = 0.3*((k-1)/2 - 1) + 0.8."""
    if sigma is None:
        sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8
    x = np.arange(k, dtype=np.float64) - (k - 1) / 2.0
    g = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    g /= g.sum()
    return np.outer(g, g).astype(np.float32)


def mean_filter(img, k=3):
    return cv2.filter2D(img, -1, mean_kernel(k), borderType=cv2.BORDER_REFLECT_101)


def gaussian_filter(img, k=5, sigma=None):
    return cv2.filter2D(img, -1, gaussian_kernel(k, sigma), borderType=cv2.BORDER_REFLECT_101)


def _median_channel(ch, k):
    pad = k // 2
    p = np.pad(ch, pad, mode='edge')
    windows = np.lib.stride_tricks.sliding_window_view(p, (k, k))      # (H, W, k, k)
    return np.median(windows.reshape(ch.shape[0], ch.shape[1], k * k), axis=-1).astype(np.uint8)


def median_filter(img, k=3):
    if img.ndim == 2:
        return _median_channel(img, k)
    return np.dstack([_median_channel(img[..., c], k) for c in range(img.shape[2])])


# ------------------------------------------------------- contrast (histograms)
def _on_value_channel(img, fn):
    """Apply fn(uint8 2-D array) to grey images directly, or to the V channel of RGB images."""
    if img.ndim == 2:
        return fn(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hsv[..., 2] = fn(hsv[..., 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def histogram(ch):
    """256-bin histogram of a uint8 channel (our own histogram code)."""
    return np.bincount(ch.ravel(), minlength=256)


def _equalize_channel(ch):
    hist = histogram(ch)
    cdf = hist.cumsum()
    cdf_min = cdf[np.nonzero(hist)[0][0]]
    n = ch.size
    if cdf_min == n:                                   # constant image
        return ch.copy()
    lut = np.round((cdf - cdf_min) / (n - cdf_min) * 255.0).clip(0, 255).astype(np.uint8)
    return lut[ch]


def equalize_hist(img):
    """Histogram equalisation: spread the cumulative histogram evenly over 0..255."""
    return _on_value_channel(img, _equalize_channel)


def _stretch_channel(ch, p_low, p_high):
    hist = histogram(ch)
    present = np.nonzero(hist)[0]                      # grey levels that really occur
    cdf = hist.cumsum() / ch.size
    lo = max(int(np.searchsorted(cdf, p_low / 100.0)), int(present[0]))
    hi = min(int(np.searchsorted(cdf, p_high / 100.0)), int(present[-1]))
    if hi <= lo:
        return ch.copy()
    out = (ch.astype(np.float32) - lo) * 255.0 / (hi - lo)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def contrast_stretch(img, p_low=1, p_high=99):
    """Linear stretch: the p_low-th percentile -> 0 and the p_high-th percentile -> 255."""
    return _on_value_channel(img, lambda c: _stretch_channel(c, p_low, p_high))


# --------------------------------------------------------------- normalisation
def _normalize_channel(ch, target_mean, target_std):
    x = ch.astype(np.float32)
    s = x.std()
    if s < 1e-6:
        return ch.copy()
    out = target_mean + target_std * (x - x.mean()) / s
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def normalize_intensity(img, target_mean=128, target_std=64):
    """Per-image intensity normalisation: every image gets the same mean and spread of brightness."""
    return _on_value_channel(img, lambda c: _normalize_channel(c, target_mean, target_std))


# -------------------------------------------------------------------- resizing
def resize(img, size):
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


# -------------------------------------------------------------------- pipeline
def preprocess(img, size=128, filt=None, ksize=3, contrast=None, normalize=False):
    """One call = one configuration. Change ONE argument at a time for Table 1.1.

    filt     : None | 'mean' | 'gaussian' | 'median'
    contrast : None | 'equalize' | 'stretch'
    Order: resize -> filter -> contrast -> normalise.
    """
    out = resize(img, size)
    if filt == 'mean':
        out = mean_filter(out, ksize)
    elif filt == 'gaussian':
        out = gaussian_filter(out, ksize)
    elif filt == 'median':
        out = median_filter(out, ksize)
    elif filt is not None:
        raise ValueError(filt)
    if contrast == 'equalize':
        out = equalize_hist(out)
    elif contrast == 'stretch':
        out = contrast_stretch(out)
    elif contrast is not None:
        raise ValueError(contrast)
    if normalize:
        out = normalize_intensity(out)
    return out
