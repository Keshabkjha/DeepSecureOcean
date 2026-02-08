import torch
from torch import nn

from secure_ocean_system.decoder.model import SecureDecoder
from secure_ocean_system.encoder.model import SecureEncoder


class PlainAutoencoder(nn.Module):
    def __init__(
        self,
        base_channels: int = 32,
        bottleneck_channels: int = 128,
        skip_channels: tuple[int, int, int] = (16, 16, 16),
    ):
        super().__init__()
        self.encoder = SecureEncoder(
            base_channels=base_channels,
            bottleneck_channels=bottleneck_channels,
            skip_channels=skip_channels,
        )
        self.decoder = SecureDecoder(
            base_channels=base_channels,
            bottleneck_channels=bottleneck_channels,
            skip_channels=skip_channels,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2, x3, x4 = self.encoder(x)
        latent = self.encoder.build_latent(x1, x2, x3, x4)
        return self.decoder(latent)
