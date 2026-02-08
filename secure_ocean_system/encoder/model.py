import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.1, norm: str = "instance"):
        super().__init__()
        norm_layer = nn.InstanceNorm2d if norm == "instance" else nn.BatchNorm2d
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            norm_layer(channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            norm_layer(channels),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, norm: str = "instance"):
        super().__init__()
        norm_layer = nn.InstanceNorm2d if norm == "instance" else nn.BatchNorm2d
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            norm_layer(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            norm_layer(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SecureEncoder(nn.Module):
    def __init__(
        self,
        base_channels: int = 32,
        bottleneck_channels: int = 128,
        skip_channels: tuple[int, int, int] = (16, 16, 16),
        dropout: float = 0.1,
        norm: str = "instance",
    ):
        super().__init__()
        self.skip_channels = skip_channels
        self.down1 = ConvBlock(3, base_channels, norm=norm)
        self.down2 = ConvBlock(base_channels, base_channels * 2, norm=norm)
        self.down3 = ConvBlock(base_channels * 2, base_channels * 4, norm=norm)

        self.pool = nn.MaxPool2d(2)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_channels * 4, bottleneck_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            ResidualBlock(bottleneck_channels, dropout=dropout, norm=norm),
            ResidualBlock(bottleneck_channels, dropout=dropout, norm=norm),
        )

        self.skip_proj = nn.ModuleList(
            [
                nn.Conv2d(base_channels, skip_channels[0], kernel_size=1),
                nn.Conv2d(base_channels * 2, skip_channels[1], kernel_size=1),
                nn.Conv2d(base_channels * 4, skip_channels[2], kernel_size=1),
            ]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x1 = self.down1(x)
        x2 = self.down2(self.pool(x1))
        x3 = self.down3(self.pool(x2))
        x4 = self.bottleneck(self.pool(x3))
        return x1, x2, x3, x4

    def build_latent(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        x3: torch.Tensor,
        x4: torch.Tensor,
    ) -> torch.Tensor:
        target_size = x4.shape[-2:]
        skip1 = torch.nn.functional.adaptive_avg_pool2d(self.skip_proj[0](x1), target_size)
        skip2 = torch.nn.functional.adaptive_avg_pool2d(self.skip_proj[1](x2), target_size)
        skip3 = torch.nn.functional.adaptive_avg_pool2d(self.skip_proj[2](x3), target_size)
        return torch.cat([x4, skip1, skip2, skip3], dim=1)
