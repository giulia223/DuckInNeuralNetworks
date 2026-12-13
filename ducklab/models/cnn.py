"""Small CNN (RQ3): two conv + max-pool stages, then two fully connected layers."""
from __future__ import annotations

import torch
from torch import nn

DEFAULT_DUCK_LAYERS = ["conv2.weight", "fc1.weight"]


class CNN(nn.Module):
    def __init__(self, in_channels: int = 1, n_classes: int = 10, img_size: int = 28):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        side = img_size // 4
        self.fc1 = nn.Linear(64 * side * side, 128)
        self.fc2 = nn.Linear(128, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = torch.relu(self.fc1(x.flatten(1)))
        return self.fc2(x)


def build(in_channels: int = 1, n_classes: int = 10, img_size: int | None = None) -> nn.Module:
    """img_size defaults to 28 (MNIST / Fashion-MNIST) for 1 channel and 32 (CIFAR-10) for 3."""
    if img_size is None:
        img_size = 28 if in_channels == 1 else 32
    return CNN(in_channels, n_classes, img_size)
