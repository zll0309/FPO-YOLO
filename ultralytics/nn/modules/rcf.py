# Ultralytics YOLO, AGPL-3.0 license
"""Residual cross-scale fusion for YOLO feature pyramids."""

import torch
import torch.nn as nn

from .conv import Conv

__all__ = ("RCF",)


class RCF(nn.Module):
    """Add a bounded local cross-scale residual to an unchanged Concat.

    Both input branches are always preserved at unit strength. The learned
    residual models local agreement and disagreement after channel alignment;
    its zero-initialized output makes the initial module exactly Concat.
    """

    def __init__(self, c1, c2, reduction=8, max_gain=0.15):
        super().__init__()
        if reduction < 1:
            raise ValueError(f"reduction must be positive, got {reduction}")
        if not 0.0 < max_gain <= 1.0:
            raise ValueError(f"max_gain must be in (0, 1], got {max_gain}")

        self.c1, self.c2 = int(c1), int(c2)
        self.max_gain = float(max_gain)
        hidden = max((c1 + c2) // reduction, 8)
        self.proj1 = Conv(c1, hidden, 1, 1)
        self.proj2 = Conv(c2, hidden, 1, 1)
        self.local1 = Conv(hidden, hidden, 3, 1, g=hidden)
        self.local2 = Conv(hidden, hidden, 3, 1, g=hidden)
        self.mix = nn.Sequential(
            Conv(hidden * 4, hidden, 1, 1),
            Conv(hidden, hidden, 3, 1, g=hidden),
        )
        self.out = nn.Conv2d(hidden, c1 + c2, 1, bias=True)
        self.gain_logit = nn.Parameter(torch.zeros(1))

        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("RCF requires exactly two feature inputs")
        first, second = x
        if first.shape[-2:] != second.shape[-2:]:
            raise ValueError(f"RCF requires aligned features, got {first.shape[-2:]} and {second.shape[-2:]}")
        if first.shape[1] != self.c1 or second.shape[1] != self.c2:
            raise ValueError(
                f"RCF expected channels ({self.c1}, {self.c2}), got ({first.shape[1]}, {second.shape[1]})"
            )

        base = torch.cat((first, second), dim=1)
        a = self.local1(self.proj1(first))
        b = self.local2(self.proj2(second))
        relation = self.mix(torch.cat((a, b, a * b, (a - b).abs()), dim=1))
        residual = self.out(relation).to(base.dtype)
        gain = self.max_gain * torch.sigmoid(self.gain_logit).to(base.dtype)
        return base + gain * residual
