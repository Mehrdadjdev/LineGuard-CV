"""Patch features from the middle layers of a frozen ImageNet backbone.

Middle layers (2 and 3) describe local texture and structure. Earlier layers are too
generic, later ones are tuned to ImageNet classes and have too little spatial detail.
"""

from collections.abc import Sequence

import numpy as np
import timm
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F

from lineguard.runtime.preprocess import PreprocessSpec, preprocess

# The torchvision ImageNet weights used in the PatchCore paper.
PRETRAINED = {
    "resnet18": "resnet18.tv_in1k",
    "wide_resnet50_2": "wide_resnet50_2.tv_in1k",
}


class PatchExtractor(nn.Module):
    """Maps ``(N, 3, 224, 224)`` images to ``(N, 28 * 28, C)`` patch features."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        # Averaging a 3x3 neighbourhood makes a patch tolerant to small shifts.
        self.pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        layer2, layer3 = self.backbone(x)
        layer2, layer3 = self.pool(layer2), self.pool(layer3)
        layer3 = F.interpolate(layer3, size=layer2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([layer2, layer3], dim=1).flatten(2).transpose(1, 2)


def create_extractor(backbone: str, pretrained: bool = True, seed: int = 0) -> PatchExtractor:
    """Create a frozen extractor. ``seed`` only matters without pretrained weights."""
    if backbone not in PRETRAINED:
        raise ValueError(f"unknown backbone {backbone!r}; expected one of {sorted(PRETRAINED)}")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = timm.create_model(
            PRETRAINED[backbone], pretrained=pretrained, features_only=True, out_indices=(2, 3)
        )
    extractor = PatchExtractor(model).eval()
    extractor.requires_grad_(False)
    return extractor


def pick_device(name: str = "auto") -> str:
    """Resolve ``auto`` to CUDA, Apple MPS or CPU, in that order."""
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def extract(
    extractor: PatchExtractor,
    images: Sequence[NDArray[np.uint8]],
    device: str = "cpu",
    batch_size: int = 16,
    spec: PreprocessSpec | None = None,
) -> NDArray[np.float32]:
    """Patch features of BGR uint8 images as a NumPy array."""
    spec = spec or PreprocessSpec()
    extractor = extractor.to(device)
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = torch.from_numpy(preprocess(images[start : start + batch_size], spec))
            chunks.append(extractor(batch.to(device)).cpu().numpy())
    return np.concatenate(chunks).astype(np.float32)
