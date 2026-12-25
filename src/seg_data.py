"""Images and trimap masks at 256x256 for the semantic segmentation model.

The resized arrays are cached once under data/seg_cache_256/ (git-ignored), so training never waits for JPEG
decoding. Augmentation runs on the GPU, on TRAIN batches only.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from data import load_split, read_rgb, read_trimap

SEG_SIZE = 256
SEG_CLASSES = ("pet", "background", "border")  # class index = trimap value - 1
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CACHE_DIR = os.environ.get("PET_SEG_CACHE", os.path.join("data", f"seg_cache_{SEG_SIZE}"))


def resize_image(img, size=SEG_SIZE):
    """Area interpolation when shrinking, bilinear when a side has to grow."""
    shrink = img.shape[0] >= size and img.shape[1] >= size
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)


def trimap_to_mask(trimap, size=SEG_SIZE):
    """Trimap (1 pet, 2 background, 3 border) -> class indices 0, 1, 2 at size x size, nearest neighbour."""
    if trimap.ndim != 2 or trimap.min() < 1 or trimap.max() > 3:
        raise ValueError("a trimap must be a 2-D array with the values 1, 2 and 3")
    return cv2.resize(trimap, (size, size), interpolation=cv2.INTER_NEAREST) - 1


def _load_one(name):
    img, tri = read_rgb(name), read_trimap(name)
    if img.shape[:2] != tri.shape:
        raise ValueError(f"{name}: image {img.shape[:2]} and trimap {tri.shape} differ in size")
    return resize_image(img), trimap_to_mask(tri)


def load_seg_arrays(split, cache_dir=CACHE_DIR):
    """(names, images uint8 (N,256,256,3), masks uint8 (N,256,256)) in split-file order."""
    names = load_split(split).image_name.astype(str).to_numpy()
    paths = {k: os.path.join(cache_dir, f"{k}_{split}.npy") for k in ("names", "images", "masks")}
    if all(os.path.exists(p) for p in paths.values()):
        if np.array_equal(np.load(paths["names"]), names):
            return names, np.load(paths["images"]), np.load(paths["masks"])
    with ThreadPoolExecutor() as pool:
        pairs = list(pool.map(_load_one, names))
    images, masks = np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])
    os.makedirs(cache_dir, exist_ok=True)
    np.save(paths["images"], images)
    np.save(paths["masks"], masks)
    np.save(paths["names"], names.astype("U"))  # last: its presence marks a complete cache
    return names, images, masks


def to_batch(images, masks, device):
    """uint8 arrays -> float images in [0, 1] (B,3,H,W) and int64 masks (B,H,W) on the device."""
    x = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float().div_(255)
    return x, torch.from_numpy(masks).to(device).long()


def normalise(x):
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def augment(x, y, gen):
    """Random horizontal flip, zoom-in crop (1.0 to 1.5x) and brightness/contrast jitter (+-20 %).

    The image is sampled bilinearly and the mask with nearest neighbour on the same grid, so both stay aligned
    and the mask keeps only the classes 0, 1, 2. `gen` is a CPU generator, which makes every epoch repeatable.
    """
    b = x.shape[0]
    u = torch.rand(b, 6, generator=gen)
    flip = torch.where(u[:, 0] < 0.5, -1.0, 1.0)
    scale = 1.0 / (1.0 + 0.5 * u[:, 1])           # visible fraction of the image
    tx = (2 * u[:, 2] - 1) * (1 - scale)          # the crop window stays inside the image
    ty = (2 * u[:, 3] - 1) * (1 - scale)
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0], theta[:, 0, 2] = scale * flip, tx
    theta[:, 1, 1], theta[:, 1, 2] = scale, ty
    grid = F.affine_grid(theta.to(x.device), x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    y = F.grid_sample(y[:, None].float(), grid, mode="nearest", padding_mode="border",
                      align_corners=False)[:, 0].long()
    brightness = (0.8 + 0.4 * u[:, 4]).view(b, 1, 1, 1).to(x.device)
    contrast = (0.8 + 0.4 * u[:, 5]).view(b, 1, 1, 1).to(x.device)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    return (((x - mean) * contrast + mean) * brightness).clamp_(0, 1), y
