"""Backbone-specific Gaussian features and shared relevance head."""
import hashlib
import torch
from torch import nn


def projection(width, backbone, seed=0):
    key = f"{backbone}:{width}:{seed}".encode()
    rng = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
    return torch.randn(width, 2048, generator=rng) / (2048 ** 0.5)


class MLPClassifier(nn.Module):
    def __init__(self, input_dim=2048, hidden_dim=128):
        super().__init__()
        self.model = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                                   nn.Linear(hidden_dim, 1), nn.Sigmoid())

    def forward(self, features):
        return self.model(features).squeeze(-1)


class Router(nn.Module):
    def __init__(self, head, width, backbone, seed=0):
        super().__init__()
        self.head = head
        self.register_buffer("P", projection(width, backbone, seed), persistent=False)

    def forward(self, hidden):
        return self.head(hidden.to(self.P) @ self.P)
