"""CenterNet-style network: centre heatmap, box size and centre offset at stride 4."""

import math

import numpy as np
import timm
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F

STRIDE = 4
_CHANNELS = 64
_PRIOR = 0.01  # start with "no carrier" everywhere, or the first steps are unstable


def _head(out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(_CHANNELS, _CHANNELS, 3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(_CHANNELS, out_channels, 1),
    )


class CenterNet(nn.Module):
    """timm backbone, top-down feature pyramid, three convolutional heads."""

    def __init__(self, backbone: str = "resnet18.tv_in1k", pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            backbone, pretrained=pretrained, features_only=True, out_indices=(1, 2, 3, 4)
        )
        channels: list[int] = self.backbone.feature_info.channels()  # type: ignore[union-attr, operator]
        self.lateral = nn.ModuleList(nn.Conv2d(c, _CHANNELS, 1) for c in channels)
        self.smooth = nn.Conv2d(_CHANNELS, _CHANNELS, 3, padding=1)
        self.heatmap, self.size, self.offset = _head(1), _head(2), _head(2)
        nn.init.constant_(self.heatmap[-1].bias, math.log(_PRIOR / (1 - _PRIOR)))  # type: ignore[arg-type]

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        features = [
            lateral(f) for lateral, f in zip(self.lateral, self.backbone(images), strict=True)
        ]
        x = features[-1]
        for finer in reversed(features[:-1]):
            x = finer + F.interpolate(x, size=finer.shape[-2:], mode="nearest")
        x = F.relu(self.smooth(x))
        return torch.sigmoid(self.heatmap(x)), F.softplus(self.size(x)), self.offset(x)


def encode(
    boxes: NDArray[np.float32], partial: NDArray[np.float32], width: int, height: int
) -> dict[str, NDArray[np.float32]]:
    """Training targets on the output grid. Boxes are in network input pixels.

    ``weight`` is 0 around carriers that are cut by the border: calling them present or
    absent would both be wrong when only a few pixels are missing.
    """
    w, h = width // STRIDE, height // STRIDE
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    target = {
        "heatmap": np.zeros((1, h, w), np.float32),
        "size": np.zeros((2, h, w), np.float32),
        "offset": np.zeros((2, h, w), np.float32),
        "mask": np.zeros((1, h, w), np.float32),
        "weight": np.ones((1, h, w), np.float32),
    }
    for box in boxes / STRIDE:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        bw, bh = box[2] - box[0], box[3] - box[1]
        x, y = min(int(cx), w - 1), min(int(cy), h - 1)
        spread = max(bw, bh) / 12
        blob = np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * spread**2))
        target["heatmap"][0] = np.maximum(target["heatmap"][0], blob)
        target["size"][:, y, x] = bw, bh
        target["offset"][:, y, x] = cx - x, cy - y
        target["mask"][0, y, x] = 1.0
    for box in partial / STRIDE:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        radius = max(box[2] - box[0], box[3] - box[1]) / 4
        target["weight"][0][(xs - cx) ** 2 + (ys - cy) ** 2 < radius**2] = 0.0
    target["weight"][target["mask"] > 0] = 1.0
    return target


def detection_loss(
    outputs: tuple[Tensor, Tensor, Tensor], target: dict[str, Tensor]
) -> dict[str, Tensor]:
    """Penalty-reduced focal loss on the heatmap, L1 at the centres."""
    predicted, size, offset = outputs
    p = predicted.clamp(1e-4, 1 - 1e-4)
    truth, mask = target["heatmap"], target["mask"]
    positive = mask * (1 - p) ** 2 * torch.log(p)
    negative = (1 - mask) * (1 - truth) ** 4 * p**2 * torch.log(1 - p)
    count = mask.sum().clamp(min=1.0)
    heat = -((positive + negative) * target["weight"]).sum() / count
    size_l1 = ((size - target["size"]).abs() * mask).sum() / count
    offset_l1 = ((offset - target["offset"]).abs() * mask).sum() / count
    return {
        "heatmap": heat,
        "size": size_l1,
        "offset": offset_l1,
        "total": heat + 0.1 * size_l1 + offset_l1,
    }
