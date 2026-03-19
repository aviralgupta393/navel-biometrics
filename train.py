"""
Navel biometrics classifier — EfficientNetB0 with two-phase transfer learning.

Phase 1: Backbone frozen, train classifier head only (fast convergence).
Phase 2: Full fine-tuning with low learning rate (refinement).
"""
import os
import json
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# ── Display names shown in the demo ──────────────────────────────────────────
CLASS_DISPLAY_NAMES = {
    "Karthik_MrutulKritik_8Yrs":  "Mrutul Kritik (8 yrs)",
    "Karthik_Sakthibalan_1.5Yrs": "Sakthibalan (1.5 yrs)",
    "Madhav_Aditya_3Yrs":         "Aditya (3 yrs)",
    "Madhav_Advaith_5Yrs":        "Advaith (5 yrs)",
    "Vijay_Ira_4Yrs":             "Ira (4 yrs)",
    "Vijay_Ishaan_25d":           "Ishaan (25 days)",
}

IMG_SIZE   = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.85, 1.15)),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, val_tf


def build_loaders(data_dir, batch_size):
    train_tf, val_tf = get_transforms()
    train_ds = datasets.ImageFolder(str(Path(data_dir) / "train"), transform=train_tf)
    val_ds   = datasets.ImageFolder(str(Path(data_dir) / "val"),   transform=val_tf)

    # Weighted sampler to handle class imbalance
    counts   = np.array([len(os.listdir(Path(data_dir) / "train" / c))
                         for c in train_ds.classes])
    weights  = 1.0 / counts
    sample_w = [weights[label] for _, label in train_ds.samples]
    sampler  = WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                              num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)
    return train_loader, val_loader, train_ds.classes


def build_model(num_classes):
    try:
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    except AttributeError:
        model = models.efficientnet_b0(pretrained=True)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
            out  = model(imgs)
            loss = criterion(out, labels)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item()
            correct    += (out.argmax(1) == labels).sum().item()
            total      += labels.size(0)
    return total_loss / len(loader), 100 * correct / total


def train(data_dir="data", model_dir="model", batch_size=8,
          phase1_epochs=15, phase2_epochs=15):

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    train_loader, val_loader, class_names = build_loaders(data_dir, batch_size)
    num_classes = len(class_names)
    print(f"Classes ({num_classes}): {class_names}")
    print(f"Train samples: {len(train_loader.dataset)}  |  Val samples: {len(val_loader.dataset)}")

    model = build_model(num_classes).to(device)

    # Class weights for loss (extra guard on top of sampler)
    counts = np.array([len(os.listdir(Path(data_dir) / "train" / c))
                       for c in class_names], dtype=float)
    class_w = torch.tensor(counts.sum() / (num_classes * counts), dtype=torch.float).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_w)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc = 0.0
    Path(model_dir).mkdir(exist_ok=True)

    # ── Phase 1: frozen backbone ──────────────────────────────────────────────
    print("\n=== Phase 1: training classifier head ===")
    for param in model.features.parameters():
        param.requires_grad = False
    optimizer  = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
    scheduler  = CosineAnnealingLR(optimizer, T_max=phase1_epochs)

    for epoch in range(phase1_epochs):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        vl_loss, vl_acc = run_epoch(model, val_loader,   criterion, optimizer, device, train=False)
        scheduler.step()
        history["train_loss"].append(tr_loss); history["train_acc"].append(tr_acc)
        history["val_loss"].append(vl_loss);   history["val_acc"].append(vl_acc)
        print(f"[P1 {epoch+1:02d}/{phase1_epochs}]  "
              f"train {tr_loss:.3f}/{tr_acc:.1f}%  |  val {vl_loss:.3f}/{vl_acc:.1f}%")
        if vl_acc > best_acc:
            best_acc = vl_acc
            _save(model, class_names, model_dir)

    # ── Phase 2: fine-tune full network ──────────────────────────────────────
    print("\n=== Phase 2: fine-tuning full network ===")
    for param in model.parameters():
        param.requires_grad = True
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=phase2_epochs)

    for epoch in range(phase2_epochs):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        vl_loss, vl_acc = run_epoch(model, val_loader,   criterion, optimizer, device, train=False)
        scheduler.step()
        history["train_loss"].append(tr_loss); history["train_acc"].append(tr_acc)
        history["val_loss"].append(vl_loss);   history["val_acc"].append(vl_acc)
        print(f"[P2 {epoch+1:02d}/{phase2_epochs}]  "
              f"train {tr_loss:.3f}/{tr_acc:.1f}%  |  val {vl_loss:.3f}/{vl_acc:.1f}%")
        if vl_acc > best_acc:
            best_acc = vl_acc
            _save(model, class_names, model_dir)

    print(f"\nBest val accuracy: {best_acc:.1f}%")
    _plot_history(history, model_dir)


def _save(model, class_names, model_dir):
    display_names = [CLASS_DISPLAY_NAMES.get(c, c) for c in class_names]
    torch.save({
        "model_state_dict": model.state_dict(),
        "class_names":      class_names,
        "display_names":    display_names,
    }, Path(model_dir) / "best_model.pth")
    print("  → saved best model")


def _plot_history(history, model_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(history["train_loss"]) + 1)
    ax1.plot(epochs, history["train_loss"], label="train")
    ax1.plot(epochs, history["val_loss"],   label="val")
    ax1.axvline(15, color="gray", linestyle="--", linewidth=0.8, label="phase boundary")
    ax1.set_title("Loss"); ax1.legend()
    ax2.plot(epochs, history["train_acc"], label="train")
    ax2.plot(epochs, history["val_acc"],   label="val")
    ax2.axvline(15, color="gray", linestyle="--", linewidth=0.8, label="phase boundary")
    ax2.set_title("Accuracy (%)"); ax2.legend()
    plt.tight_layout()
    path = Path(model_dir) / "training_curves.png"
    plt.savefig(path, dpi=150)
    print(f"Training curves saved to {path}")
    plt.close()


def prepare_splits(raw_dir="data/raw", split_dir="data", val_size=0.2, seed=42):
    """
    Utility: split raw/<class>/ images into data/train/ and data/val/.
    Call this once before training if your data isn't already split.
    """
    import shutil
    from sklearn.model_selection import train_test_split

    raw_path   = Path(raw_dir)
    split_path = Path(split_dir)
    for subset in ("train", "val"):
        (split_path / subset).mkdir(parents=True, exist_ok=True)

    for cls_dir in sorted(raw_path.iterdir()):
        if not cls_dir.is_dir():
            continue
        imgs = sorted([f for f in cls_dir.iterdir()
                       if f.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        if len(imgs) < 2:
            # Too few images — duplicate into both splits so neither is empty
            train_imgs, val_imgs = imgs, imgs
            print(f"  {cls_dir.name}: only {len(imgs)} image(s), copying to both train and val")
        else:
            train_imgs, val_imgs = train_test_split(
                imgs, test_size=val_size, random_state=seed)

        for subset, files in (("train", train_imgs), ("val", val_imgs)):
            dest = split_path / subset / cls_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(f, dest / f.name)

        print(f"  {cls_dir.name}: {len(train_imgs)} train, {len(val_imgs)} val")
    print("Split complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",      default="data")
    parser.add_argument("--model_dir",     default="model")
    parser.add_argument("--batch_size",    type=int, default=8)
    parser.add_argument("--phase1_epochs", type=int, default=15)
    parser.add_argument("--phase2_epochs", type=int, default=15)
    parser.add_argument("--prepare_splits", action="store_true",
                        help="Split raw/ images into train/val before training")
    args = parser.parse_args()

    if args.prepare_splits:
        prepare_splits(raw_dir=args.data_dir, split_dir="data_split")

    train(data_dir="data_split" if args.prepare_splits else args.data_dir, model_dir=args.model_dir,
          batch_size=args.batch_size,
          phase1_epochs=args.phase1_epochs,
          phase2_epochs=args.phase2_epochs)
