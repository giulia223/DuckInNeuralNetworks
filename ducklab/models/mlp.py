"""The base paper's network: two equally wide hidden ReLU layers."""
from __future__ import annotations

import torch
from torch import nn

DEFAULT_DUCK_LAYERS = ["fc2.weight"]


class MLP(nn.Module):
    def __init__(self, in_dim: int = 784, width: int = 512, n_classes: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, width)
        self.fc2 = nn.Linear(width, width)
        self.fc3 = nn.Linear(width, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.fc1(x.flatten(1)))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


def build(in_dim: int = 784, width: int = 512, n_classes: int = 10) -> nn.Module:
    return MLP(in_dim, width, n_classes)
