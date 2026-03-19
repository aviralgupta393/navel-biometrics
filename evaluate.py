"""
Evaluate the trained model with a confusion matrix and per-class accuracy.

Because the dataset is tiny, evaluation uses repeated random splits
(5 runs × random 80/20 stratified split) and reports mean ± std accuracy,
giving a more reliable picture than a single split.
"""
import argparse
import random
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from torchvision import transforms, models
from sklearn.metrics import confusion_matrix, classification_report

IMG_SIZE      = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

EVAL_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    num_classes = len(ckpt["class_names"])
    try:
        model = models.efficientnet_b0(weights=None)
    except Exception:
        model = models.efficientnet_b0(pretrained=False)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval().to(device)
    return model, ckpt["class_names"], ckpt.get("display_names", ckpt["class_names"])


def load_all_images(data_dir):
    """Returns {class_name: [path, ...]} from data/<class>/ structure."""
    data_path = Path(data_dir)
    image_dict = defaultdict(list)
    exts = {".jpg", ".jpeg", ".png"}
    for cls_dir in sorted(data_path.iterdir()):
        if not cls_dir.is_dir():
            continue
        imgs = [f for f in cls_dir.iterdir() if f.suffix.lower() in exts]
        if imgs:
            image_dict[cls_dir.name] = sorted(imgs)
    return image_dict


def predict_image(model, path, device):
    img = Image.open(path).convert("RGB")
    tensor = EVAL_TF(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
    return probs


def single_run(model, image_dict, class_names, device, val_fraction=0.2, seed=0):
    rng = random.Random(seed)
    y_true, y_pred = [], []

    for cls_idx, cls_name in enumerate(class_names):
        imgs = image_dict.get(cls_name, [])
        if len(imgs) < 2:
            continue  # skip classes with < 2 images (can't split)
        n_val = max(1, int(len(imgs) * val_fraction))
        val_imgs = rng.sample(imgs, n_val)
        for path in val_imgs:
            probs = predict_image(model, path, device)
            y_true.append(cls_idx)
            y_pred.append(int(np.argmax(probs)))

    return y_true, y_pred


def evaluate(checkpoint="model/best_model.pth", data_dir="data",
             n_runs=5, model_dir="model"):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names, display_names = load_model(checkpoint, device)
    image_dict = load_all_images(data_dir)

    print(f"Evaluating over {n_runs} repeated random splits ...\n")
    all_accs = []
    all_y_true, all_y_pred = [], []

    for run in range(n_runs):
        y_true, y_pred = single_run(model, image_dict, class_names, device, seed=run)
        acc = 100 * sum(t == p for t, p in zip(y_true, y_pred)) / max(len(y_true), 1)
        all_accs.append(acc)
        all_y_true.extend(y_true)
        all_y_pred.extend(y_pred)

    print(f"Accuracy: {np.mean(all_accs):.1f}% ± {np.std(all_accs):.1f}%")
    print()

    # Confusion matrix (aggregated across all runs)
    valid_cls  = [i for i, c in enumerate(class_names) if len(image_dict.get(c, [])) >= 2]
    valid_disp = [display_names[i] for i in valid_cls]
    cm = confusion_matrix(all_y_true, all_y_pred, labels=valid_cls)

    print("Classification report:")
    print(classification_report(all_y_true, all_y_pred,
                                 labels=valid_cls, target_names=valid_disp, zero_division=0))

    _plot_confusion_matrix(cm, valid_disp, model_dir)

    # Note about classes with too few images
    skipped = [c for c in class_names if len(image_dict.get(c, [])) < 2]
    if skipped:
        print(f"Note: {skipped} excluded from evaluation (< 2 images each).")


def _plot_confusion_matrix(cm, labels, model_dir):
    fig, ax = plt.subplots(figsize=(8, 6))
    # Normalize by row (true class)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm  = np.divide(cm.astype(float), row_sums,
                         out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
    sns.heatmap(cm_norm, annot=cm, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax,
                vmin=0, vmax=1, linewidths=0.5)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (counts, colour = row-normalised)")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    path = Path(model_dir) / "confusion_matrix.png"
    plt.savefig(path, dpi=150)
    print(f"\nConfusion matrix saved to {path}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="model/best_model.pth")
    parser.add_argument("--data_dir",   default="data")
    parser.add_argument("--n_runs",     type=int, default=5)
    parser.add_argument("--model_dir",  default="model")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.data_dir, args.n_runs, args.model_dir)
