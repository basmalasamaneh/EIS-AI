import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from config import IMAGE_SIZE, NUM_FRAMES


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def sample_frame_indices(frame_count: int, num_frames: int) -> np.ndarray:
    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    if frame_count >= num_frames:
        return np.linspace(0, frame_count - 1, num_frames).astype(int)

    indices = list(range(frame_count))
    indices.extend([frame_count - 1] * (num_frames - frame_count))
    return np.array(indices, dtype=int)


def load_video_frames(video_path: str, num_frames: int = NUM_FRAMES, image_size: int = IMAGE_SIZE) -> torch.Tensor:
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        capture.release()
        raise RuntimeError(f"Invalid frame count for video: {video_path}")

    indices = sample_frame_indices(frame_count, num_frames)
    frames = []
    for frame_index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame = capture.read()
        if not ok:
            if frames:
                frames.append(frames[-1].copy())
                continue
            capture.release()
            raise RuntimeError(f"Could not read frame {frame_index} from {video_path}")

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA)
        frames.append(frame)

    capture.release()

    array = np.stack(frames).astype(np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(0, 3, 1, 2)
    return transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)(tensor)


class AccidentVideoDataset(Dataset):
    """Returns video tensors shaped [T, C, H, W] and scalar float labels."""

    def __init__(self, dataset_index_csv, split: str):
        self.df = pd.read_csv(dataset_index_csv)
        self.df = self.df[self.df["split"] == split].reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"No rows found for split '{split}' in {dataset_index_csv}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        video = load_video_frames(row["video_path"])
        label = torch.tensor(float(row["label"]), dtype=torch.float32)
        return video, label
