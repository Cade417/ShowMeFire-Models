"""Small residual U-Net. PyTorch is training-only; serving uses ONNX Runtime."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Sequential):
    def __init__(self, inputs, outputs):
        super().__init__(nn.Conv2d(inputs, outputs, 3, padding=1), nn.GroupNorm(4, outputs), nn.SiLU(),
                         nn.Conv2d(outputs, outputs, 3, padding=1), nn.GroupNorm(4, outputs), nn.SiLU())


class ResidualUNet(nn.Module):
    def __init__(self, inputs, outputs=2, width=16):
        super().__init__()
        self.a = Block(inputs, width)
        self.b = Block(width, width*2)
        self.c = Block(width*2, width*4)
        self.d = Block(width*6, width*2)
        self.e = Block(width*3, width)
        self.head = nn.Conv2d(width, outputs, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        a = self.a(x)
        b = self.b(F.avg_pool2d(a, 2))
        c = self.c(F.avg_pool2d(b, 2))
        d = self.d(torch.cat((F.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False), b), 1))
        e = self.e(torch.cat((F.interpolate(d, size=a.shape[-2:], mode="bilinear", align_corners=False), a), 1))
        return self.head(e)


def masked_loss(prediction, target, mask):
    valid = mask.bool() & torch.isfinite(target)
    if not valid.any():
        raise ValueError("spatial batch contains no labeled cells")
    return F.smooth_l1_loss(prediction[valid], target[valid])

