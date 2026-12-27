# Ultralytics YOLO, AGPL-3.0 license
"""CAG-C3K2: frequency-guided adaptive receptive-field C3k2 block."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import C3k2
from .conv import Conv

__all__ = ("CAGC3K2",)


class _CAGBranch(nn.Module):
    """Low-cost separable receptive-field branch with optional center suppression."""

    def __init__(self, channels, kernel):
        super().__init__()
        self.horizontal = nn.Conv2d(
            channels, channels, (1, kernel), padding=(0, kernel // 2), groups=channels, bias=False
        )
        self.vertical = nn.Conv2d(
            channels, channels, (kernel, 1), padding=(kernel // 2, 0), groups=channels, bias=False
        )
        self.center = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.norm = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        peripheral = self.vertical(self.horizontal(x))
        peripheral = peripheral - torch.tanh(self.beta) * self.center(x)
        return self.act(self.norm(peripheral))


class CAGC3K2(nn.Module):
    """C3k2 with pixel-wise frequency-guided receptive-field selection.

    Sobel magnitude, Laplacian magnitude, and local variance generate the
    three-scale gate. The adaptive path is a zero-initialized residual, so
    CAGC3K2 starts exactly as the native C3k2 block.
    """

    def __init__(
        self,
        c1,
        c2,
        n=1,
        c3k=False,
        e=0.5,
        frequency_ratio=0.125,
        kernel_set="small",
        g=1,
        shortcut=True,
    ):
        super().__init__()
        if not 0.0 < float(frequency_ratio) <= 0.5:
            raise ValueError(f"frequency_ratio must be in (0, 0.5], got {frequency_ratio}")
        if kernel_set == "small":
            kernels = (5, 9, 15)
        elif kernel_set == "medium":
            kernels = (3, 7, 11)
        elif kernel_set == "deep":
            kernels = (3, 5, 7)
        else:
            raise ValueError(f"unknown CAGC3K2 kernel_set: {kernel_set}")

        hidden = max(8, round(c2 * float(frequency_ratio)))
        self.spatial = C3k2(c1, c2, n=n, c3k=c3k, e=e, g=g, shortcut=shortcut)
        self.in_proj = Conv(c1, hidden, 1, 1)
        self.branches = nn.ModuleList(_CAGBranch(hidden, k) for k in kernels)
        self.gate = nn.Conv2d(3, len(kernels), 1, bias=True)
        self.mix = Conv(hidden, hidden, 1, 1)
        self.value = nn.Conv2d(hidden, hidden * 2, 1, bias=True)
        self.output = nn.Conv2d(hidden, c2, 1, bias=True)

        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        laplace = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x, persistent=False)
        self.register_buffer("sobel_y", sobel_y, persistent=False)
        self.register_buffer("laplace", laplace, persistent=False)

        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def _depthwise_filter(self, x, kernel):
        weight = kernel.to(device=x.device, dtype=x.dtype).repeat(x.shape[1], 1, 1, 1)
        return F.conv2d(x, weight, padding=1, groups=x.shape[1])

    def _descriptor(self, x):
        gx = self._depthwise_filter(x, self.sobel_x)
        gy = self._depthwise_filter(x, self.sobel_y)
        lap = self._depthwise_filter(x, self.laplace)
        grad = torch.sqrt(gx.square() + gy.square() + 1e-6).mean(1, keepdim=True)
        lap = lap.abs().mean(1, keepdim=True)
        mean = F.avg_pool2d(x, 3, 1, 1)
        variance = (F.avg_pool2d(x.square(), 3, 1, 1) - mean.square()).clamp_min(0).mean(1, keepdim=True)
        desc = torch.cat((grad, lap, variance), 1).float()
        desc = torch.log1p(desc)
        return (desc / (desc.mean(dim=(2, 3), keepdim=True) + 1e-6)).to(x.dtype)

    def forward(self, x):
        spatial = self.spatial(x)
        z = self.in_proj(x)
        responses = self.branches
        descriptor = self._descriptor(z)
        weights = torch.softmax(self.gate(descriptor), dim=1)
        mixed = sum(branch(z) * weights[:, i : i + 1] for i, branch in enumerate(responses))
        mixed = self.mix(mixed)
        u, v = self.value(mixed).chunk(2, 1)
        adaptive = u * torch.sigmoid(v)
        return spatial + self.output(adaptive)