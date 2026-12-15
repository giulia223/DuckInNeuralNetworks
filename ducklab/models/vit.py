"""ViT-tiny (RQ3): patch 4 on 32x32, dim 128, depth 4, 4 heads, MLP 256, CLS token, pre-norm.

Attention is written by hand with one qkv Linear, so it is a single 2-D weight that can hold a duck
(and is covered by ducklab.init and ducklab.runner.weight_names like any other Linear).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

DEFAULT_DUCK_LAYERS = ["blocks.0.attn.qkv.weight", "blocks.3.attn.qkv.weight", "blocks.3.mlp.fc1.weight"]


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-2, -1)) * (d // self.heads) ** -0.5
        out = attn.softmax(dim=-1) @ v
        return self.proj(out.transpose(1, 2).reshape(b, n, d))


class MLPBlock(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLPBlock(dim, mlp_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class ViT(nn.Module):
    def __init__(self, img_size: int = 32, patch: int = 4, in_channels: int = 3, dim: int = 128,
                 depth: int = 4, heads: int = 4, mlp_dim: int = 256, n_classes: int = 10):
        super().__init__()
        n_patches = (img_size // patch) ** 2
        self.patch_embed = nn.Conv2d(in_channels, dim, patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches + 1, dim) * 0.02)
        self.blocks = nn.ModuleList(Block(dim, heads, mlp_dim) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x).flatten(2).transpose(1, 2)          # (b, n_patches, dim)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x[:, 0]))


def build(img_size: int = 32, patch: int = 4, in_channels: int = 3, dim: int = 128, depth: int = 4,
          heads: int = 4, mlp_dim: int = 256, n_classes: int = 10) -> nn.Module:
    return ViT(img_size, patch, in_channels, dim, depth, heads, mlp_dim, n_classes)
