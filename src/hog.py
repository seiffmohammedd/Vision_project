"""HOG (Histogram of Oriented Gradients)

No ready-made descriptor is used. Library help only for colour conversion to grey.

Pipeline
  1. grey image -> gradients gx, gy with the [-1, 0, 1] kernel
  2. magnitude and unsigned orientation (0..180 degrees)
  3. per cell (cell x cell pixels): histogram of orientations, each pixel votes with its magnitude
  4. blocks of block x block cells (stride = 1 cell): concatenate the cell histograms and
     normalise with L2-Hys (L2 normalise, clip at 0.2, L2 normalise again)
  5. concatenate all blocks -> feature vector

pooled_hog: a much shorter vector. The cell histograms are summed over a coarse grid x grid layout
and each region is L2-normalised.
"""
import cv2
import numpy as np

EPS = 1e-5


def _to_grey(img):
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img.astype(np.float64)


def _gradients(g):
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    return gx, gy


def cell_histograms(img, cell=8, nbins=9):
    """Orientation histogram of every cell. Returns an array (cells_down, cells_across, nbins)."""
    g = _to_grey(img)
    gx, gy = _gradients(g)
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0          # unsigned orientation in [0, 180)
    cr, cc = g.shape[0] // cell, g.shape[1] // cell
    mag, ang = mag[:cr * cell, :cc * cell], ang[:cr * cell, :cc * cell]
    width = 180.0 / nbins
    which = np.minimum((ang // width).astype(int), nbins - 1)
    hist = np.zeros((cr, cc, nbins))
    for k in range(nbins):
        votes = np.where(which == k, mag, 0.0)
        hist[:, :, k] = votes.reshape(cr, cell, cc, cell).sum(axis=(1, 3)) / (cell * cell)
    return hist


def _l2hys(v, clip=0.2):
    v = v / np.sqrt((v ** 2).sum(axis=-1, keepdims=True) + EPS ** 2)
    v = np.minimum(v, clip)
    return v / np.sqrt((v ** 2).sum(axis=-1, keepdims=True) + EPS ** 2)


def hog(img, cell=8, block=2, nbins=9):
    """Full HOG vector with block normalisation."""
    h = cell_histograms(img, cell, nbins)
    cr, cc, _ = h.shape
    if cr < block or cc < block:
        raise ValueError('image too small for this cell/block size')
    win = np.lib.stride_tricks.sliding_window_view(h, (block, block), axis=(0, 1))   # (nbr, nbc, nbins, b, b)
    blocks = win.transpose(0, 1, 3, 4, 2).reshape(cr - block + 1, cc - block + 1, -1)
    return _l2hys(blocks).ravel().astype(np.float32)


def hog_length(size, cell=8, block=2, nbins=9):
    n = size // cell
    return (n - block + 1) ** 2 * block * block * nbins


def hog_names(size, cell=8, block=2, nbins=9):
    """One readable name per column (used for the feature dictionary)."""
    n = size // cell - block + 1
    return [f'hog_block{br}_{bc}_cell{i}{j}_ori{o}'
            for br in range(n) for bc in range(n)
            for i in range(block) for j in range(block) for o in range(nbins)]


def pooled_hog(img, cell=8, nbins=9, grid=4):
    """Low-dimensional HOG: grid x grid regions x nbins values (e.g. 4*4*9 = 144)."""
    h = cell_histograms(img, cell, nbins)
    cr, cc, _ = h.shape
    rows = np.array_split(np.arange(cr), grid)
    cols = np.array_split(np.arange(cc), grid)
    out = np.stack([h[np.ix_(r, c)].sum(axis=(0, 1)) for r in rows for c in cols])    # (grid*grid, nbins)
    return (out / np.sqrt((out ** 2).sum(axis=1, keepdims=True) + EPS ** 2)).ravel().astype(np.float32)


def pooled_hog_names(nbins=9, grid=4):
    return [f'pooledhog_region{i}_{j}_ori{o}' for i in range(grid) for j in range(grid) for o in range(nbins)]
