"""Image-derived turbidity supervision following manuscript Eq. (3)."""

from __future__ import annotations

import torch


def turbidity_pseudo_label(images: torch.Tensor, gamma: float = 0.3, eps: float = 1e-5) -> torch.Tensor:
    """Compute exp(-gamma * Var(G) / (mean(I) + eps)) for BCHW images in [0, 255].

    I is the channel-mean intensity. G is the gradient magnitude from horizontal
    and vertical forward differences on their common (H-1, W-1) interior grid.
    Population variance (correction=0) measures all gradient pixels in each image.
    Keep the 0-255 intensity scale: the ratio is not invariant to rescaling.
    No training-set calibration or batch-dependent normalization is used.
    """
    if images.ndim != 4 or min(images.shape[-2:]) < 2:
        raise ValueError("Expected BCHW images with height and width at least 2")
    if gamma < 0 or eps <= 0:
        raise ValueError("gamma must be nonnegative and eps must be positive")
    gray = images.float().mean(dim=1)
    dx = gray[:, :-1, 1:] - gray[:, :-1, :-1]
    dy = gray[:, 1:, :-1] - gray[:, :-1, :-1]
    magnitude = torch.sqrt(dx.square() + dy.square())
    gradient_variance = magnitude.flatten(1).var(dim=1, correction=0)
    mean_intensity = gray.flatten(1).mean(dim=1)
    return torch.exp(-gamma * gradient_variance / (mean_intensity + eps))
