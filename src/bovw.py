"""Method 3: Bag of Visual Words (BoVW) using OpenCV SIFT and K-Means.

Pipeline:
1. Resize RGB image to fixed resolution (default 224x224) and convert to grayscale.
2. Detect keypoints and compute 128-D SIFT descriptors (OpenCV).
3. Subsample at most `max_desc_per_image` (200) descriptors per TRAIN image (seed=42).
4. Fit K-Means visual vocabulary on TRAIN descriptors only.
5. Assign every descriptor of each image to its nearest visual word and L1-normalise.
"""
import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans


def extract_sift_descriptors(rgb_img, image_size=224, sift=None):
    """Resize image to (image_size, image_size), convert to gray, and extract SIFT descriptors.

    Returns
    -------
    keypoints : tuple of cv2.KeyPoint
    descriptors : np.ndarray of shape (N, 128), dtype float32 (empty (0, 128) if none found)
    """
    if sift is None:
        sift = cv2.SIFT_create()

    if image_size is not None:
        resized = cv2.resize(rgb_img, (image_size, image_size), interpolation=cv2.INTER_AREA)
    else:
        resized = rgb_img

    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    keypoints, descriptors = sift.detectAndCompute(gray, None)

    if descriptors is None or len(descriptors) == 0:
        return keypoints, np.empty((0, 128), dtype=np.float32)

    return keypoints, np.asarray(descriptors, dtype=np.float32)


def subsample_descriptors(descriptors_list, max_per_image=200, seed=42):
    """Reproducibly subsample at most `max_per_image` SIFT descriptors from each TRAIN image."""
    rng = np.random.default_rng(seed)
    sampled = []
    for desc in descriptors_list:
        if desc is None or len(desc) == 0:
            continue
        if len(desc) > max_per_image:
            idx = rng.choice(len(desc), size=max_per_image, replace=False)
            sampled.append(desc[idx])
        else:
            sampled.append(desc)

    if not sampled:
        raise ValueError("No SIFT descriptors available to build visual vocabulary.")

    return np.vstack(sampled).astype(np.float32)


class BoVWEncoder:
    """Bag-of-Visual-Words encoder fitted strictly on TRAIN SIFT descriptors."""

    def __init__(self, vocab_size=200, max_desc_per_image=200, image_size=224, seed=42):
        self.vocab_size = int(vocab_size)
        self.max_desc_per_image = int(max_desc_per_image)
        self.image_size = image_size
        self.seed = int(seed)
        self.kmeans_ = None

    def fit(self, train_descriptors_list):
        """Fit visual vocabulary on subsampled TRAIN descriptors."""
        train_pool = subsample_descriptors(
            train_descriptors_list,
            max_per_image=self.max_desc_per_image,
            seed=self.seed,
        )
        self.kmeans_ = MiniBatchKMeans(
            n_clusters=self.vocab_size,
            random_state=self.seed,
            batch_size=4096,
            n_init=3,
            max_iter=100,
        )
        self.kmeans_.fit(train_pool)
        return self

    def transform_one(self, descriptors):
        """Encode one image's SIFT descriptors into an L1-normalised histogram (vocab_size,)."""
        if self.kmeans_ is None:
            raise RuntimeError("BoVWEncoder must be fitted before calling transform.")

        hist = np.zeros(self.vocab_size, dtype=np.float32)
        if descriptors is None or len(descriptors) == 0:
            return hist  # Explicit zero histogram when no keypoints are detected

        words = self.kmeans_.predict(np.asarray(descriptors, dtype=np.float32))
        counts = np.bincount(words, minlength=self.vocab_size).astype(np.float32)
        total = float(counts.sum())
        if total > 0.0:
            hist = counts / total
        return hist

    def transform(self, descriptors_list):
        """Encode a list of per-image descriptor arrays into (N_images, vocab_size) float32."""
        if len(descriptors_list) == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        return np.vstack([self.transform_one(d) for d in descriptors_list]).astype(np.float32)


def get_bovw_feature_names(vocab_size):
    """Return canonical column names: bovw_word_000, bovw_word_001, ..."""
    width = max(3, len(str(vocab_size - 1)))
    return [f"bovw_word_{i:0{width}d}" for i in range(vocab_size)]


def build_bovw_feature_dictionary(vocab_size, image_size=224, max_desc_per_image=200, seed=42):
    """Build feature dictionary entries matching the team JSON schema."""
    names = get_bovw_feature_names(vocab_size)
    res = [image_size, image_size] if image_size is not None else "original"
    entries = []
    for idx, name in enumerate(names):
        entries.append({
            "index": idx,
            "name": name,
            "method": "BoVW",
            "descriptor": "SIFT-BoVW",
            "calculation": (
                f"L1-normalised frequency of visual word {idx} from K-Means "
                f"(V={vocab_size}, max {max_desc_per_image} TRAIN SIFT descriptors/image, seed={seed})"
            ),
            "preprocessing": f"RGB resized to {image_size}x{image_size} (INTER_AREA), converted to grayscale",
            "resolution": res,
            "vocabulary_size": vocab_size,
            "seed": seed,
        })
    return entries
