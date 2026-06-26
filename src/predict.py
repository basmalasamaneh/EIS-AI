import argparse
from pathlib import Path

import torch

from config import BEST_MODEL_PATH, DEVICE
from dataset import load_video_frames
from model import build_model


def predict(video_path: str) -> tuple[str, float]:
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video path does not exist: {path}")
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model checkpoint. Run train.py first: {BEST_MODEL_PATH}")

    device = torch.device(DEVICE)
    checkpoint = torch.load(BEST_MODEL_PATH, map_location=device)
    model = build_model().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    video = load_video_frames(str(path)).unsqueeze(0).to(device)
    with torch.no_grad():
        logit = model(video)
        probability = torch.sigmoid(logit).item()

    predicted_class = "Accident" if probability >= 0.5 else "Normal"
    return predicted_class, probability


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict accident probability for one video.")
    parser.add_argument("--video_path", required=True, help="Path to an mp4 video.")
    args = parser.parse_args()

    predicted_class, probability = predict(args.video_path)
    print(f"Predicted class: {predicted_class}")
    print(f"Accident probability: {probability:.4f}")


if __name__ == "__main__":
    main()
