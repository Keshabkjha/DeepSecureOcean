from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import VGG16_Weights, vgg16


def ssim_torch(x: torch.Tensor, y: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    if x.size(1) == 1:
        channels = 1
    else:
        channels = x.size(1)

    def gaussian_window(size: int, sig: float) -> torch.Tensor:
        coords = torch.arange(size, device=x.device).float() - size // 2
        g = torch.exp(-(coords**2) / (2 * sig**2))
        g = g / g.sum()
        return g

    g = gaussian_window(window_size, sigma)
    window = (g[:, None] @ g[None, :]).unsqueeze(0).unsqueeze(0)
    window = window.repeat(channels, 1, 1, 1)

    mu_x = F.conv2d(x, window, padding=window_size // 2, groups=channels)
    mu_y = F.conv2d(y, window, padding=window_size // 2, groups=channels)

    sigma_x = F.conv2d(x * x, window, padding=window_size // 2, groups=channels) - mu_x**2
    sigma_y = F.conv2d(y * y, window, padding=window_size // 2, groups=channels) - mu_y**2
    sigma_xy = F.conv2d(x * y, window, padding=window_size // 2, groups=channels) - mu_x * mu_y

    c1 = 0.01**2
    c2 = 0.03**2

    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2))
    return ssim_map.mean()


class PerceptualLoss(nn.Module):
    def __init__(self, layers: List[int] | None = None):
        super().__init__()
        self.layers = layers or [3, 8, 15]
        self.vgg = vgg16(weights=VGG16_Weights.DEFAULT).features
        for param in self.vgg.parameters():
            param.requires_grad = False
        self.vgg.eval()

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        y = (y - self.mean) / self.std

        feats_x = []
        feats_y = []
        h_x = x
        h_y = y
        for i, layer in enumerate(self.vgg):
            h_x = layer(h_x)
            h_y = layer(h_y)
            if i in self.layers:
                feats_x.append(h_x)
                feats_y.append(h_y)

        loss = 0.0
        for fx, fy in zip(feats_x, feats_y):
            loss = loss + F.l1_loss(fx, fy)
        return loss


def soft_histogram(x: torch.Tensor, bins: int = 32, min_val: float = 0.0, max_val: float = 1.0) -> torch.Tensor:
    x = torch.clamp(x, min_val, max_val)
    x = x.view(-1)
    centers = torch.linspace(min_val, max_val, bins, device=x.device)
    width = (max_val - min_val) / (bins - 1)
    dist = torch.abs(x[:, None] - centers[None, :])
    weights = torch.clamp(1.0 - dist / width, min=0.0)
    hist = weights.sum(dim=0)
    hist = hist / (hist.sum() + 1e-8)
    return hist


def entropy_loss(latent: torch.Tensor, bins: int = 32) -> torch.Tensor:
    x = torch.tanh(latent)
    x = (x + 1.0) * 0.5
    hist = soft_histogram(x, bins=bins, min_val=0.0, max_val=1.0)
    entropy = -torch.sum(hist * torch.log2(hist + 1e-8))
    return -entropy


def histogram_flatten_loss(latent: torch.Tensor, bins: int = 32) -> torch.Tensor:
    x = torch.tanh(latent)
    x = (x + 1.0) * 0.5
    hist = soft_histogram(x, bins=bins, min_val=0.0, max_val=1.0)
    uniform = torch.full_like(hist, 1.0 / bins)
    return F.mse_loss(hist, uniform)


def correlation_loss(latent: torch.Tensor) -> torch.Tensor:
    x = torch.tanh(latent)
    x = (x - x.mean(dim=(2, 3), keepdim=True))
    std = x.std(dim=(2, 3), keepdim=True) + 1e-6
    x = x / std

    horiz = x[:, :, :, 1:]
    horiz_ref = x[:, :, :, :-1]
    vert = x[:, :, 1:, :]
    vert_ref = x[:, :, :-1, :]

    corr_h = (horiz * horiz_ref).mean()
    corr_v = (vert * vert_ref).mean()
    return torch.abs(corr_h) + torch.abs(corr_v)
