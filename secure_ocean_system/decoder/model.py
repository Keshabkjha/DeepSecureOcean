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


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, norm: str = "instance"):
        super().__init__()
        norm_layer = nn.InstanceNorm2d if norm == "instance" else nn.BatchNorm2d
        self.net = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
            norm_layer(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SecureDecoder(nn.Module):
    def __init__(
        self,
        base_channels: int = 32,
        bottleneck_channels: int = 128,
        skip_channels: tuple[int, int, int] = (16, 16, 16),
        dropout: float = 0.1,
        norm: str = "instance",
    ):
        super().__init__()
        self.bottleneck_channels = bottleneck_channels
        self.skip_channels = skip_channels

        self.up1 = UpBlock(bottleneck_channels, base_channels * 4, norm=norm)
        self.res1 = ResidualBlock(base_channels * 4, dropout=dropout, norm=norm)
        self.up2 = UpBlock(base_channels * 4, base_channels * 2, norm=norm)
        self.res2 = ResidualBlock(base_channels * 2, dropout=dropout, norm=norm)
        self.up3 = UpBlock(base_channels * 2, base_channels, norm=norm)
        self.res3 = ResidualBlock(base_channels, dropout=dropout, norm=norm)

        self.skip_fuse1 = nn.Conv2d(base_channels * 4 + skip_channels[2], base_channels * 4, kernel_size=1)
        self.skip_fuse2 = nn.Conv2d(base_channels * 2 + skip_channels[1], base_channels * 2, kernel_size=1)
        self.skip_fuse3 = nn.Conv2d(base_channels + skip_channels[0], base_channels, kernel_size=1)

        self.out_conv = nn.Sequential(
            nn.Conv2d(base_channels, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        s1, s2, s3 = self.skip_channels
        bottleneck = x[:, : self.bottleneck_channels]
        skip1 = x[:, self.bottleneck_channels : self.bottleneck_channels + s1]
        skip2 = x[:, self.bottleneck_channels + s1 : self.bottleneck_channels + s1 + s2]
        skip3 = x[:, self.bottleneck_channels + s1 + s2 : self.bottleneck_channels + s1 + s2 + s3]

        x = self.up1(bottleneck)
        skip3_up = torch.nn.functional.interpolate(skip3, size=x.shape[-2:], mode="bilinear", align_corners=False)
        x = self.res1(self.skip_fuse1(torch.cat([x, skip3_up], dim=1)))

        x = self.up2(x)
        skip2_up = torch.nn.functional.interpolate(skip2, size=x.shape[-2:], mode="bilinear", align_corners=False)
        x = self.res2(self.skip_fuse2(torch.cat([x, skip2_up], dim=1)))

        x = self.up3(x)
        skip1_up = torch.nn.functional.interpolate(skip1, size=x.shape[-2:], mode="bilinear", align_corners=False)
        x = self.res3(self.skip_fuse3(torch.cat([x, skip1_up], dim=1)))

        return self.out_conv(x)
