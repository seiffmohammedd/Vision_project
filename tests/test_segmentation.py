"""Checks of the semantic segmentation part. Random weights and synthetic data: no download, no dataset."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

import run_semantic_segmentation as rs  # noqa: E402
from seg_data import augment, resize_image, trimap_to_mask  # noqa: E402
from seg_metrics import class_iou_per_image, iou_per_class, mean_iou, pixel_accuracy, pixel_confusion  # noqa: E402
from seg_model import UNetResNet34, model_summary  # noqa: E402


def test_metrics_known_values():
    t = np.array([[0, 0, 1], [1, 2, 2]])
    p = np.array([[0, 1, 1], [1, 2, 0]])
    cm = pixel_confusion(t, p)
    np.testing.assert_array_equal(cm, [[1, 1, 0], [0, 2, 0], [1, 0, 1]])
    np.testing.assert_allclose(iou_per_class(cm), [1 / 3, 2 / 3, 1 / 2])
    assert mean_iou(cm) == pytest.approx(0.5)
    assert pixel_accuracy(cm) == pytest.approx(4 / 6)


def test_metrics_perfect_absent_class_and_shape_check():
    y = np.zeros((4, 4), dtype=np.uint8)
    cm = pixel_confusion(y, y)
    assert mean_iou(cm) == 1.0 and np.isnan(iou_per_class(cm)[1])
    with pytest.raises(ValueError):
        pixel_confusion(y, y[:2])


def test_class_iou_per_image():
    t = np.array([[[0, 0], [1, 1]], [[1, 1], [1, 1]]])
    p = np.array([[[0, 1], [1, 1]], [[1, 1], [1, 1]]])
    v = class_iou_per_image(t, p, 0)
    assert v[0] == 0.5 and np.isnan(v[1])


def test_trimap_mapping_and_resize():
    tri = np.full((40, 60), 2, dtype=np.uint8)
    tri[10:30, 20:40] = 1
    tri[10:30, 38:40] = 3
    m = trimap_to_mask(tri)
    assert m.shape == (256, 256) and set(np.unique(m)) == {0, 1, 2}
    assert m[128, 100] == 0 and m[0, 0] == 1
    with pytest.raises(ValueError):
        trimap_to_mask(np.zeros((5, 5), dtype=np.uint8))
    assert resize_image(np.zeros((100, 400, 3), dtype=np.uint8)).shape == (256, 256, 3)


def test_augment_keeps_image_and_mask_aligned():
    y = torch.ones(8, 64, 64, dtype=torch.long)
    y[:, 16:48, 8:40] = 0
    x = (y == 0).float()[:, None].repeat(1, 3, 1, 1) * 0.5 + 0.2
    xa, ya = augment(x, y, torch.Generator().manual_seed(0))
    assert xa.shape == x.shape and set(ya.unique().tolist()) <= {0, 1}
    assert not torch.equal(ya, y)
    for img, m in zip(xa[:, 0], ya):  # the bright square of the image must still lie on class 0
        bright = img > (img.min() + img.max()) / 2
        assert (bright == (m == 0)).float().mean() > 0.97
    xb, yb = augment(x, y, torch.Generator().manual_seed(0))
    assert torch.equal(xa, xb) and torch.equal(ya, yb)


def test_model_output_shape_and_parameters():
    model = UNetResNet34(pretrained=False).eval()
    with torch.inference_mode():
        assert model(torch.zeros(1, 3, 256, 256)).shape == (1, 3, 256, 256)
    s = model_summary(model)
    assert s["parameters"] == s["trainable_parameters"]
    assert s["parameters_pretrained_encoder"] == 21_284_672  # torchvision ResNet-34 without its fc layer
    assert s["parameters"] == s["parameters_pretrained_encoder"] + s["parameters_new_decoder_and_head"]


def test_cosine_schedule():
    assert rs.cosine_lr(1.0, 0, 10) == 1.0
    assert rs.cosine_lr(1.0, 5, 10) == pytest.approx(0.5)
    assert rs.cosine_lr(1.0, 10, 10) == pytest.approx(0.0)


def test_training_loop_learns_a_simple_pattern(monkeypatch):
    monkeypatch.setattr(rs, "DEVICE", torch.device("cpu"))
    torch.manual_seed(0)
    masks = np.ones((8, 64, 64), dtype=np.uint8)
    masks[:, 16:48, 16:48] = 0
    images = np.where(masks[..., None] == 0, 220, 30).astype(np.uint8).repeat(3, axis=3)
    model = UNetResNet34(pretrained=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses = [rs.train_one_epoch(model, opt, images, masks, 1e-3, e, 8, batch_size=4)[0] for e in range(8)]
    assert losses[-1] < 0.5 * losses[0]
    pred, _ = rs.predict(model, images, masks)
    assert pred.shape == masks.shape and pred.dtype == np.uint8


def test_summarise_takes_best_val_epoch():
    import pandas as pd
    h = pd.DataFrame({"learning_rate": 1e-3, "epoch_budget": 3, "epoch": [1, 2, 3], "val_mean_iou": [0.5, 0.7, 0.6],
                      "train_seconds": 60.0})
    s = rs.summarise(h)
    assert s["best_epoch"] == 2 and s["training_minutes"] == 3.0


def test_test_stage_runs_only_once(tmp_path):
    (tmp_path / "table_2_2_test.csv").write_text("done")
    with pytest.raises(SystemExit):
        rs.test_stage(str(tmp_path), str(tmp_path))
    with pytest.raises(SystemExit):
        rs.val_stage(str(tmp_path), str(tmp_path))
