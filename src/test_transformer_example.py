
import time
import numpy as np

import data

from transformer import (
    load_transformer,
    transformer_features,
    transformer_names,
    DEVICE
)


print("Device:", DEVICE)

# Select one TRAIN image
train = data.load_split("train")

image_name = train.iloc[0]["image_name"]

img = data.read_rgb(image_name)

print("Image:", image_name)
print("Original image shape:", img.shape)

# Load pretrained transformer
print("\nLoading Swin-Tiny...")

model = load_transformer()

print("Model loaded successfully!")

# Extract features
start = time.perf_counter()

features = transformer_features(img, model)

elapsed = time.perf_counter() - start

names = transformer_names()

# Display results
print("\n========== RESULTS ==========")

print("Feature shape:", features.shape)
print("Feature count:", len(features))
print("Feature names count:", len(names))
print("Data type:", features.dtype)

print("Minimum value:", features.min())
print("Maximum value:", features.max())
print("Mean value:", features.mean())

print("All values finite:",
      np.isfinite(features).all())

print("Network frozen:",
      all(not p.requires_grad
          for p in model.parameters()))

print("Evaluation mode:", not model.training)

print("Extraction time (seconds):",
      round(elapsed, 4))

print("\nFirst 10 features:")

for name, value in zip(names[:10], features[:10]):
    print(f"{name}: {value:.6f}")

# Basic checks
assert features.shape == (768,)
assert features.dtype == np.float32
assert np.isfinite(features).all()
assert len(names) == len(features)
assert all(not p.requires_grad
           for p in model.parameters())
assert not model.training

print("\nAll checks passed!")
