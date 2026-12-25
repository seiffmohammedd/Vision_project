"""Milestone 2, semantic segmentation (Table 2.2): U-Net with an ImageNet ResNet-34 encoder.

    python src/run_semantic_segmentation.py              # VAL stage: tries the settings, freezes the best one
    python src/run_semantic_segmentation.py --final-test # TEST stage: scores the frozen model ONCE

VAL stage
  1. learning rate in {3e-5, 1e-4, 3e-4, 1e-3}, each trained for 8 epochs
  2. the best learning rate again with 16 epochs
  Every epoch is scored on VAL. The setting (learning rate, epoch budget) and the epoch with the highest VAL mean
  IoU are chosen and written to decisions.json. TEST is not read in this stage.

Fixed for every trial: pixel-wise cross-entropy (no class weights), AdamW (weight decay 1e-4), batch size 16,
cosine learning-rate decay to zero over the epoch budget, augmentation of seg_data.augment, seed 42.
An interrupted run continues from the last finished epoch when the same command is started again.
"""
import argparse
import json
import math
import os
import platform
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from m1_config import SEED
from seg_data import SEG_CLASSES, SEG_SIZE, augment, load_seg_arrays, normalise, to_batch
from seg_metrics import class_iou_per_image, iou_per_class, mean_iou, pixel_accuracy, pixel_confusion
from seg_model import UNetResNet34, model_summary

LEARNING_RATES = (3e-5, 1e-4, 3e-4, 1e-3)
SHORT_EPOCHS, LONG_EPOCHS = 8, 16
BATCH_SIZE, WEIGHT_DECAY = 16, 1e-4
OUT_DIR = os.path.join("results", "semantic_segmentation")
CKPT_DIR = os.path.join("data", "seg_checkpoints")  # git-ignored
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def cosine_lr(base_lr, step, total_steps):
    return 0.5 * base_lr * (1 + math.cos(math.pi * step / total_steps))


def train_one_epoch(model, optimiser, images, masks, base_lr, epoch, epochs, batch_size=BATCH_SIZE, seed=SEED):
    """One pass over TRAIN in a new random order. Returns mean loss and mean IoU on the augmented batches."""
    model.train()
    gen = torch.Generator().manual_seed(seed * 1000 + epoch)  # order and augmentation depend only on the epoch
    order = torch.randperm(len(images), generator=gen).numpy()
    steps = len(images) // batch_size  # the last incomplete batch is dropped (batch normalisation)
    loss_sum, cm = 0.0, np.zeros((3, 3), dtype=np.int64)
    for i in range(steps):
        idx = np.sort(order[i * batch_size:(i + 1) * batch_size])
        x, y = augment(*to_batch(images[idx], masks[idx], DEVICE), gen)
        for group in optimiser.param_groups:
            group["lr"] = cosine_lr(base_lr, epoch * steps + i, epochs * steps)
        logits = model(normalise(x))
        loss = F.cross_entropy(logits, y)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        loss_sum += loss.item()
        cm += pixel_confusion(y.cpu().numpy(), logits.argmax(1).cpu().numpy())
    if not math.isfinite(loss_sum):
        raise RuntimeError(f"training diverged at epoch {epoch + 1} with learning rate {base_lr}")
    return loss_sum / steps, mean_iou(cm)


@torch.inference_mode()
def predict(model, images, masks, batch_size=32):
    """Predicted classes (N,256,256) uint8 and the mean pixel cross-entropy."""
    model.eval()
    out, loss = [], 0.0
    for i in range(0, len(images), batch_size):
        x, y = to_batch(images[i:i + batch_size], masks[i:i + batch_size], DEVICE)
        logits = model(normalise(x))
        loss += F.cross_entropy(logits, y).item() * len(x)
        out.append(logits.argmax(1).byte().cpu().numpy())
    return np.concatenate(out), loss / len(images)


def scores(cm, prefix):
    row = {f"{prefix}_mean_iou": mean_iou(cm)}
    row.update({f"{prefix}_iou_{c}": v for c, v in zip(SEG_CLASSES, iou_per_class(cm))})
    row[f"{prefix}_pixel_accuracy"] = pixel_accuracy(cm)
    return row


def save_atomic(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def trial_name(lr, epochs):
    return f"lr{lr:g}_ep{epochs}"


def run_trial(lr, epochs, train, val, out_dir, ckpt_dir):
    """Train one setting; returns its history (one row per epoch). Keeps the weights of the best VAL epoch."""
    name = trial_name(lr, epochs)
    last, best = os.path.join(ckpt_dir, f"{name}_last.pt"), os.path.join(ckpt_dir, f"{name}_best.pt")
    history_csv = os.path.join(out_dir, "history", f"{name}.csv")
    if os.path.exists(history_csv) and os.path.exists(best):
        history = pd.read_csv(history_csv)
        if len(history) == epochs:
            print(f"{name}: already finished", flush=True)
            return history
    torch.manual_seed(SEED)  # same decoder initialisation in every trial
    model = UNetResNet34().to(DEVICE)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    rows = []
    if os.path.exists(last):
        state = torch.load(last, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        rows = state["rows"]
        print(f"{name}: continuing after epoch {len(rows)}", flush=True)
    for epoch in range(len(rows), epochs):
        sync()
        start = time.perf_counter()
        train_loss, train_miou = train_one_epoch(model, optimiser, train[1], train[2], lr, epoch, epochs)
        sync()
        train_s = time.perf_counter() - start
        pred, val_loss = predict(model, val[1], val[2])
        cm = pixel_confusion(val[2], pred)
        row = {"learning_rate": lr, "epoch_budget": epochs, "epoch": epoch + 1, "train_loss": train_loss,
               "train_mean_iou": train_miou, "val_loss": val_loss, **scores(cm, "val"), "train_seconds": train_s,
               "epoch_seconds": time.perf_counter() - start}
        if not rows or row["val_mean_iou"] > max(r["val_mean_iou"] for r in rows):
            save_atomic(model.state_dict(), best)
        rows.append({k: float(v) if isinstance(v, np.floating) else v for k, v in row.items()})
        save_atomic({"model": model.state_dict(), "optimiser": optimiser.state_dict(), "rows": rows}, last)
        print(f"{name} epoch {epoch + 1}/{epochs}: loss {train_loss:.4f} / {val_loss:.4f}, "
              f"VAL mIoU {row['val_mean_iou']:.4f}, {row['epoch_seconds']:.0f} s", flush=True)
    history = pd.DataFrame(rows)
    history.to_csv(history_csv, index=False)
    os.remove(last)
    return history


def summarise(history):
    """The best VAL epoch of a trial (the earliest one on a tie) as one row of Table 2.2."""
    best = history.loc[history.val_mean_iou.idxmax()]
    keep = [c for c in history.columns if c.startswith("val_")]
    return {"learning_rate": float(best.learning_rate), "epoch_budget": int(best.epoch_budget),
            "best_epoch": int(best.epoch), **{c: float(best[c]) for c in keep},
            "training_minutes": float(history.train_seconds.sum() / 60)}


def inference_ms(model, images, device, n=100, warmup=10):
    """Milliseconds per image at batch size 1: uint8 256x256 image in memory -> class map (no disk access)."""
    model = model.to(device).eval()
    times = []
    with torch.inference_mode():
        for i in range(n + warmup):
            img = images[i % len(images)][None]
            start = time.perf_counter()
            x = torch.from_numpy(img).to(device).permute(0, 3, 1, 2).float().div_(255)
            model(normalise(x)).argmax(1).byte().cpu()
            times.append(time.perf_counter() - start)
    return float(np.median(times[warmup:]) * 1000)


def hardware():
    return {"platform": platform.platform(), "processor": platform.processor(), "logical_cpus": os.cpu_count(),
            "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None,
            "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__}


def val_stage(out_dir, ckpt_dir, limit=None):
    if os.path.exists(os.path.join(out_dir, "table_2_2_test.csv")):
        raise SystemExit("TEST has already been scored, so the settings are frozen. The VAL stage will not run again.")
    os.makedirs(os.path.join(out_dir, "history"), exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    train, val = (tuple(a[:limit] for a in load_seg_arrays(s)) for s in ("train", "val"))
    short, long = (1, 2) if limit else (SHORT_EPOCHS, LONG_EPOCHS)
    trials = [summarise(run_trial(lr, short, train, val, out_dir, ckpt_dir)) for lr in LEARNING_RATES]
    best_lr = max(trials, key=lambda t: t["val_mean_iou"])["learning_rate"]
    trials.append(summarise(run_trial(best_lr, long, train, val, out_dir, ckpt_dir)))
    table = pd.DataFrame(trials)
    table["chosen"] = table.index == table.val_mean_iou.idxmax()
    table.to_csv(os.path.join(out_dir, "table_2_2_val_trials.csv"), index=False)
    chosen = trials[int(table.val_mean_iou.idxmax())]

    model = UNetResNet34(pretrained=False)
    model.load_state_dict(torch.load(os.path.join(
        ckpt_dir, trial_name(chosen["learning_rate"], chosen["epoch_budget"]) + "_best.pt"), weights_only=True))
    model.to(DEVICE)
    pred, _ = predict(model, val[1], val[2])
    np.savetxt(os.path.join(out_dir, "confusion_val.csv"), pixel_confusion(val[2], pred), fmt="%d", delimiter=",")
    decisions = {
        "chosen": chosen, "rule": "highest VAL mean IoU over learning rate, epoch budget and epoch",
        "checkpoint": trial_name(chosen["learning_rate"], chosen["epoch_budget"]) + "_best.pt",
        "fixed": {"loss": "pixel-wise cross-entropy, no class weights", "optimiser": "AdamW",
                  "weight_decay": WEIGHT_DECAY, "batch_size": BATCH_SIZE, "schedule": "cosine to 0", "seed": SEED,
                  "input": f"{SEG_SIZE}x{SEG_SIZE}"},
        "model": model_summary(model), "images": {"train": len(train[0]), "val": len(val[0])},
        "hardware": hardware()}
    if DEVICE.type == "cuda":
        decisions["inference_ms_gpu"] = inference_ms(model, val[1], DEVICE)
    decisions["inference_ms_cpu"] = inference_ms(model, val[1], torch.device("cpu"), n=30, warmup=3)
    with open(os.path.join(out_dir, "decisions.json"), "w") as f:
        json.dump(decisions, f, indent=2)
    print(table.to_string(index=False))


def test_stage(out_dir, ckpt_dir):
    target = os.path.join(out_dir, "table_2_2_test.csv")
    if os.path.exists(target):
        raise SystemExit(f"{target} exists: TEST has already been scored once.")
    with open(os.path.join(out_dir, "decisions.json")) as f:
        decisions = json.load(f)
    model = UNetResNet34(pretrained=False)
    model.load_state_dict(torch.load(os.path.join(ckpt_dir, decisions["checkpoint"]), weights_only=True))
    model.to(DEVICE)
    names, images, masks = load_seg_arrays("test")
    pred, _ = predict(model, images, masks)
    cm = pixel_confusion(masks, pred)
    # Kept for the comparison with Mask R-CNN on the same TEST images (Table 2.3 part of the brief).
    np.savez_compressed(os.path.join(out_dir, "test_predictions_256.npz"), names=names.astype("U"), masks=pred)
    pd.DataFrame({"image_name": names, "pet_iou": class_iou_per_image(masks, pred, 0)}).to_csv(
        os.path.join(out_dir, "test_pet_iou_per_image.csv"), index=False)
    np.savetxt(os.path.join(out_dir, "confusion_test.csv"), cm, fmt="%d", delimiter=",")
    c = decisions["chosen"]
    row = {"model": "U-Net (ResNet-34 encoder)", "learning_rate": c["learning_rate"],
           "epoch_budget": c["epoch_budget"], "best_epoch": c["best_epoch"],
           **{k: v for k, v in c.items() if k.startswith("val_") and k != "val_loss"}, **scores(cm, "test"),
           "parameters": decisions["model"]["parameters"], "size_mb": decisions["model"]["size_mb"],
           "training_minutes": c["training_minutes"], "inference_ms_gpu": decisions.get("inference_ms_gpu"),
           "inference_ms_cpu": decisions["inference_ms_cpu"]}
    pd.DataFrame([row]).to_csv(target, index=False)
    print(pd.Series(row).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final-test", action="store_true", help="score the frozen model on TEST (once)")
    ap.add_argument("--limit", type=int, help="smoke test on the first N images; output goes to a *_smoke folder")
    args = ap.parse_args()
    if args.limit and args.final_test:
        ap.error("--limit cannot be combined with --final-test")
    if args.limit:
        val_stage(OUT_DIR + "_smoke", CKPT_DIR + "_smoke", args.limit)
    elif args.final_test:
        test_stage(OUT_DIR, CKPT_DIR)
    else:
        val_stage(OUT_DIR, CKPT_DIR)


if __name__ == "__main__":
    main()
