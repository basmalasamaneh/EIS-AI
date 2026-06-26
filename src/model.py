import torch
import torch.nn as nn
from torchvision import models

from config import DROPOUT


class CNNGRUAccidentClassifier(nn.Module):
    def __init__(self, hidden_size: int = 256, dropout: float = DROPOUT, pretrained: bool = True):
        super().__init__()
        try:
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            backbone = models.resnet18(weights=weights)
        except Exception:
            backbone = models.resnet18(weights=None)

        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.temporal = nn.GRU(
            input_size=feature_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, videos: torch.Tensor) -> torch.Tensor:
        # videos: [B, T, C, H, W]
        batch_size, time_steps, channels, height, width = videos.shape
        frames = videos.reshape(batch_size * time_steps, channels, height, width)
        features = self.backbone(frames)
        features = features.reshape(batch_size, time_steps, -1)
        _, hidden = self.temporal(features)
        logits = self.classifier(hidden[-1]).squeeze(1)
        return logits


def build_model() -> nn.Module:
    return CNNGRUAccidentClassifier()
