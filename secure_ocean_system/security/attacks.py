from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from secure_ocean_system.config import AttackConfig


class LatentAttackPipeline:
    def __init__(self, config: AttackConfig):
        self.config = config

    def __call__(self, x: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        y = x

        if self.config.blur_kernel_size > 1:
            kernel = torch.ones((1, 1, self.config.blur_kernel_size, self.config.blur_kernel_size), device=y.device)
            kernel = kernel / kernel.numel()
            kernel = kernel.repeat(y.size(1), 1, 1, 1)
            y = F.conv2d(y, kernel, padding=self.config.blur_kernel_size // 2, groups=y.size(1))

        if self.config.noise_std > 0:
            noise = torch.randn(y.shape, device=y.device, generator=generator) * self.config.noise_std
            y = y + noise

        if self.config.dropout_prob > 0:
            keep_prob = 1.0 - self.config.dropout_prob
            mask = torch.rand(y.shape, device=y.device, generator=generator) < keep_prob
            y = y * mask

        if self.config.quantization_levels and self.config.quantization_levels > 1:
            levels = float(self.config.quantization_levels - 1)
            y = torch.tanh(y)
            y = torch.round((y + 1.0) * 0.5 * levels) / levels
            y = (y * 2.0) - 1.0

        if self.config.bit_flip_prob > 0:
            flip_mask = torch.rand(y.shape, device=y.device, generator=generator) < self.config.bit_flip_prob
            y = torch.where(flip_mask, -y, y)

        if self.config.block_dropout_size and self.config.block_dropout_size > 1:
            block = self.config.block_dropout_size
            _, _, h, w = y.shape
            if h >= block and w >= block:
                top = int(torch.randint(0, h - block + 1, (1,), device=y.device, generator=generator).item())
                left = int(torch.randint(0, w - block + 1, (1,), device=y.device, generator=generator).item())
                y[:, :, top : top + block, left : left + block] = 0.0

        return y
