import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import (
    ALLOW_CPU_TRAINING,
    BATCH_SIZE,
    BEST_MODEL_PATH,
    DATASET_INDEX_CSV,
    DEVICE,
    EPOCHS,
    LEARNING_RATE,
    MODEL_DIR,
    NUM_WORKERS,
    PATIENCE,
    PLOTS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    USE_AMP,
    WEIGHT_DECAY,
)
from dataset import AccidentVideoDataset
from model import build_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def print_device_info(device: torch.device) -> None:
    cuda_available = torch.cuda.is_available()
    print(f"Selected device: {device}")
    print(f"CUDA available: {cuda_available}")
    print(f"ALLOW_CPU_TRAINING: {ALLOW_CPU_TRAINING}")
    if cuda_available:
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
        print(f"CUDA version: {torch.version.cuda}")
        print(f"CUDA device count: {torch.cuda.device_count()}")


def build_dataloader(dataset, shuffle: bool, device: torch.device) -> DataLoader:
    dataloader_kwargs = {
        "batch_size": BATCH_SIZE,
        "shuffle": shuffle,
        "num_workers": NUM_WORKERS,
        "pin_memory": device.type == "cuda",
    }
    if NUM_WORKERS > 0:
        dataloader_kwargs["persistent_workers"] = True
    return DataLoader(dataset, **dataloader_kwargs)


def make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_context(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, amp_enabled: bool = False):
    is_train = optimizer is not None
    model.train(is_train)
    losses, labels, preds = [], [], []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for videos, targets in tqdm(loader, desc="train" if is_train else "val"):
            videos = videos.to(device, non_blocking=device.type == "cuda")
            targets = targets.to(device, non_blocking=device.type == "cuda")

            with autocast_context(amp_enabled):
                logits = model(videos)
                loss = criterion(logits, targets)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and amp_enabled:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            probabilities = torch.sigmoid(logits).detach().cpu().numpy()
            batch_preds = (probabilities >= 0.5).astype(int)
            labels.extend(targets.detach().cpu().numpy().astype(int).tolist())
            preds.extend(batch_preds.tolist())
            losses.append(loss.item())

    return {
        "loss": float(np.mean(losses)),
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, zero_division=0),
    }


def plot_history(history: pd.DataFrame) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history["epoch"], history["train_accuracy"], label="train acc")
    axes[1].plot(history["epoch"], history["val_accuracy"], label="val acc")
    axes[1].plot(history["epoch"], history["val_f1"], label="val f1")
    axes[1].set_title("Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "training_curves.png", dpi=150)
    plt.close(fig)


def compute_train_pos_weight(dataset_index_csv, device: torch.device) -> torch.Tensor:
    df = pd.read_csv(dataset_index_csv)
    train_df = df[df["split"] == "train"]
    negative_count = int((train_df["label"] == 0).sum())
    positive_count = int((train_df["label"] == 1).sum())

    if positive_count == 0:
        raise ValueError("Training split has zero positive Accident samples; cannot compute pos_weight.")
    if negative_count == 0:
        raise ValueError("Training split has zero negative Normal samples; cannot compute pos_weight.")

    pos_weight_value = negative_count / positive_count
    print(f"Train class counts: Normal/label=0: {negative_count}, Accident/label=1: {positive_count}")
    print(f"Using BCEWithLogitsLoss pos_weight: {pos_weight_value:.6f}")
    return torch.tensor([pos_weight_value], dtype=torch.float32, device=device)


def main() -> None:
    if not DATASET_INDEX_CSV.exists():
        raise FileNotFoundError(f"Missing dataset index. Run prepare_metadata.py first: {DATASET_INDEX_CSV}")

    seed_everything(RANDOM_SEED)
    device = torch.device(DEVICE)
    print_device_info(device)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    train_dataset = AccidentVideoDataset(DATASET_INDEX_CSV, split="train")
    val_dataset = AccidentVideoDataset(DATASET_INDEX_CSV, split="val")
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(val_dataset)}")

    pos_weight = compute_train_pos_weight(DATASET_INDEX_CSV, device)
    amp_enabled = device.type == "cuda" and USE_AMP
    print(f"AMP enabled: {amp_enabled}")

    if device.type == "cpu" and not ALLOW_CPU_TRAINING:
        raise SystemExit("CUDA GPU is not available. Training stopped because ALLOW_CPU_TRAINING=False.")

    train_loader = build_dataloader(train_dataset, shuffle=True, device=device)
    val_loader = build_dataloader(val_dataset, shuffle=False, device=device)

    model = build_model().to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler = make_grad_scaler(enabled=amp_enabled)

    best_val_loss = float("inf")
    stale_epochs = 0
    history = []

    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer, scaler, amp_enabled)
        val_metrics = run_epoch(model, val_loader, criterion, device, amp_enabled=amp_enabled)

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_f1": train_metrics["f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_f1": val_metrics["f1"],
        }
        history.append(row)
        print(row)

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            stale_epochs = 0
            torch.save({"model_state_dict": model.state_dict(), "config": {"threshold": 0.5}}, BEST_MODEL_PATH)
            print(f"Saved best model to {BEST_MODEL_PATH}")
        else:
            stale_epochs += 1
            print(f"No validation loss improvement for {stale_epochs}/{PATIENCE} epochs")

        if stale_epochs >= PATIENCE:
            print("Early stopping triggered.")
            break

    history_df = pd.DataFrame(history)
    history_df.to_csv(REPORTS_DIR / "training_history.csv", index=False)
    plot_history(history_df)
    print(f"Saved training history: {REPORTS_DIR / 'training_history.csv'}")
    print(f"Saved training curves: {PLOTS_DIR / 'training_curves.png'}")


if __name__ == "__main__":
    main()
