"""
MLP classifier used by Personalised Speculative Decoding (PSD).

The classifier takes a target-model hidden state and predicts whether
the next token is *factual* (class 0) or *personalised* (class 1).
The prediction is then mapped to a per-token relaxation coefficient
``lambda`` (paper Eq. 14) that controls how aggressively the draft
distribution is accepted during verification.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MLPClassifier(nn.Module):
    """Two-hidden-layer MLP that classifies tokens as factual vs personalised.

    The architecture matches the one used at training time so that the
    saved state dict loads cleanly.

    Parameters
    ----------
    input_dim : int
        Hidden size of the target model that produces the input features.
    hidden_dim : int
        Width of the two hidden layers.
    """

    def __init__(self, input_dim: int = 2048, hidden_dim: int = 128) -> None:
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 2),  # 2-class logits
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute per-position class logits.

        Parameters
        ----------
        x : torch.Tensor
            Either ``(batch, input_dim)`` or ``(batch, seq_len, input_dim)``.

        Returns
        -------
        torch.Tensor
            Logits of shape ``(batch, 2)`` or ``(batch, seq_len, 2)``,
            matching the rank of the input.
        """
        original_shape = x.shape
        if len(original_shape) == 2:
            x = x.unsqueeze(1)  # (batch, 1, dim)

        batch_size, seq_len, input_dim = x.shape
        x = x.view(-1, input_dim)
        out = self.model(x)
        out = out.view(batch_size, seq_len, 2)

        if len(original_shape) == 2:
            out = out.squeeze(1)
        return out
