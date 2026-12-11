"""Step 2: the PyTorch models.

Both models output a LOGIT (a raw score, any real number). Applying the sigmoid
function squashes it into a probability between 0 and 1. We keep the sigmoid
out of the model because the loss function (BCEWithLogitsLoss) applies it
internally in a numerically safer way.
"""
import torch
from torch import nn


class LogisticModel(nn.Module):
    """Logistic regression written in PyTorch: one weight per feature plus a bias.

    logit = w1*x1 + w2*x2 + ... + b        probability = sigmoid(logit)
    """

    def __init__(self, n_features: int):
        super().__init__()
        self.linear = nn.Linear(n_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(1)


class MLP(nn.Module):
    """A small neural network: features -> hidden layer (ReLU) -> one logit.

    ReLU lets the model capture interactions a straight line can't (e.g. "rest
    matters more when the opponent is strong"). Dropout randomly switches off
    hidden units during training so the model can't just memorize games.
    """

    def __init__(self, n_features: int, hidden: int = 16, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)