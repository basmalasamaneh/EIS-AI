import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import BEST_MODEL_PATH, BATCH_SIZE, DATASET_INDEX_CSV, DEVICE, NUM_WORKERS, PLOTS_DIR, REPORTS_DIR
from dataset import AccidentVideoDataset
from model import build_model


def collect_predictions(model, loader, device):
    model.eval()
    labels, preds, probs = [], [], []
    with torch.no_grad():
        for videos, targets in tqdm(loader, desc="test"):
            videos = videos.to(device)
            logits = model(videos)
            probabilities = torch.sigmoid(logits).cpu().numpy()
            batch_preds = (probabilities >= 0.5).astype(int)
            labels.extend(targets.numpy().astype(int).tolist())
            preds.extend(batch_preds.tolist())
            probs.extend(probabilities.tolist())
    return np.array(labels), np.array(preds), np.array(probs)


def plot_confusion_matrix(cm: np.ndarray) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks([0, 1], labels=["Normal", "Accident"])
    ax.set_yticks([0, 1], labels=["Normal", "Accident"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(col, row, int(cm[row, col]), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def main() -> None:
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model checkpoint. Run train.py first: {BEST_MODEL_PATH}")

    device = torch.device(DEVICE)
    print(f"Using device: {device}")

    dataset = AccidentVideoDataset(DATASET_INDEX_CSV, split="test")
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    checkpoint = torch.load(BEST_MODEL_PATH, map_location=device)
    model = build_model().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    labels, preds, _ = collect_predictions(model, loader, device)
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    metrics = {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1_score": f1_score(labels, preds, zero_division=0),
        "confusion_matrix": cm.tolist(),
        "threshold": 0.5,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with (REPORTS_DIR / "test_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    report = classification_report(
        labels,
        preds,
        labels=[0, 1],
        target_names=["Normal", "Accident"],
        zero_division=0,
        output_dict=True,
    )
    pd.DataFrame(report).transpose().to_csv(REPORTS_DIR / "classification_report.csv")
    plot_confusion_matrix(cm)

    print(json.dumps(metrics, indent=2))
    print(f"Saved test metrics: {REPORTS_DIR / 'test_metrics.json'}")
    print(f"Saved classification report: {REPORTS_DIR / 'classification_report.csv'}")
    print(f"Saved confusion matrix plot: {PLOTS_DIR / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
