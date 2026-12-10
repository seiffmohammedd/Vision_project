"""Formal checks of the frozen Swin-Tiny extractor. Uses random weights so no download is needed;
the architecture, preprocessing and freezing are identical to the official IMAGENET1K_V1 run."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from transformer import FEATURE_DIM, load_transformer, model_summary, transformer_features, transformer_names  # noqa: E402,E501


@pytest.fixture(scope="module")
def model():
    return load_transformer(pretrained=False)


def test_frozen_eval_mode_and_no_head(model):
    assert not model.training
    assert all(not p.requires_grad for p in model.parameters())
    assert isinstance(model.head, torch.nn.Identity)
    s = model_summary(model)
    assert s["trainable_parameters"] == 0
    assert 27_000_000 < s["parameters_backbone_without_head"] < 28_000_000


def test_one_vector_per_image_any_input_size(model):
    for shape in ((300, 200, 3), (64, 64, 3)):
        img = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
        v = transformer_features(img, model)
        assert v.shape == (FEATURE_DIM,) and v.dtype == np.float32 and np.all(np.isfinite(v))


def test_deterministic_and_names(model):
    img = np.random.default_rng(1).integers(0, 256, (120, 160, 3), dtype=np.uint8)
    np.testing.assert_array_equal(transformer_features(img, model), transformer_features(img, model))
    names = transformer_names()
    assert len(names) == FEATURE_DIM == len(set(names)) and names[0] == "swin_t_000"
