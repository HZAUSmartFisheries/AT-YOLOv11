from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def turbidity_pseudo_label(
    images: torch.Tensor, gamma: float = 0.3, eps: float = 1e-5
) -> torch.Tensor:
    if images.ndim != 4 or min(images.shape[-2:]) < 3:
        raise ValueError("Expected BCHW images with height and width at least 3")
    if gamma < 0 or eps <= 0:
        raise ValueError("gamma must be nonnegative and eps must be positive")

    gray = images.float().mean(dim=1, keepdim=True)
    sobel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=gray.device,
        dtype=gray.dtype,
    ).view(1, 1, 3, 3)
    sobel_y = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=gray.device,
        dtype=gray.dtype,
    ).view(1, 1, 3, 3)

    gx = F.conv2d(gray, sobel_x, padding=1)
    gy = F.conv2d(gray, sobel_y, padding=1)
    magnitude = torch.hypot(gx, gy)

    gradient_variance = magnitude.flatten(1).var(dim=1, correction=0)
    mean_intensity = gray.flatten(1).mean(dim=1)
    return torch.exp(-gamma * gradient_variance / (mean_intensity + eps))
