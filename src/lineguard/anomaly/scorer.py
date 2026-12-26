"""Nearest-neighbour anomaly scoring against the memory bank.

Everything from patch features to the smoothed anomaly map is one module, so the exported
ONNX graph contains the complete scoring rule and there is no second implementation.
"""

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F

_SIGMA = 4.0 / 224  # share of the image side; 4 pixels at 224 as in the paper


def _gaussian_kernel(sigma: float) -> Tensor:
    radius = int(4 * sigma + 0.5)
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    return kernel / kernel.sum()


class Scorer(nn.Module):
    """Maps ``(N, P, C)`` patch features to image scores and anomaly maps."""

    bank_t: Tensor
    bank_sq: Tensor
    kernel: Tensor

    def __init__(self, bank: NDArray[np.float32], out_size: int = 224) -> None:
        super().__init__()
        memory = torch.from_numpy(np.ascontiguousarray(bank))
        self.register_buffer("bank_t", memory.T.contiguous())
        self.register_buffer("bank_sq", (memory**2).sum(1))
        self.register_buffer("kernel", _gaussian_kernel(_SIGMA * out_size))
        self.out_size = out_size

    def patch_scores(self, features: Tensor) -> Tensor:
        """Euclidean distance of every patch to its nearest bank entry, ``(N, P)``."""
        query_sq = (features**2).sum(-1)
        # |a - b|^2 = |a|^2 - 2ab + |b|^2; |a|^2 does not change which b is nearest.
        partial = self.bank_sq - 2.0 * torch.matmul(features, self.bank_t)
        return torch.sqrt(torch.clamp(query_sq + partial.amin(-1), min=0.0))

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        patches = self.patch_scores(features)
        side = round(features.shape[1] ** 0.5)
        grid = patches.reshape(-1, 1, side, side)
        size = (self.out_size, self.out_size)
        upsampled = F.interpolate(grid, size=size, mode="bilinear", align_corners=False)
        pad = self.kernel.shape[0] // 2
        padded = F.pad(upsampled, (pad, pad, pad, pad), mode="replicate")
        smooth = F.conv2d(padded, self.kernel.view(1, 1, 1, -1))
        smooth = F.conv2d(smooth, self.kernel.view(1, 1, -1, 1))
        return patches.amax(1), smooth[:, 0]


def score(
    scorer: Scorer, features: NDArray[np.float32], device: str = "cpu", batch_size: int = 8
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Image scores ``(N,)`` and anomaly maps ``(N, H, W)`` as NumPy arrays."""
    scorer = scorer.to(device).eval()
    scores, maps = [], []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batch = torch.from_numpy(features[start : start + batch_size]).to(device)
            image_score, anomaly_map = scorer(batch)
            scores.append(image_score.cpu().numpy())
            maps.append(anomaly_map.cpu().numpy())
    return np.concatenate(scores), np.concatenate(maps)
