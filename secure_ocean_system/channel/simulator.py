import torch
import torch.nn.functional as F


class UnderwaterChannelSimulator:
    def __init__(self, noise_std: float = 0.02, blur_kernel_size: int = 5, attenuation: float = 0.9, packet_loss_prob: float = 0.05, redundancy_factor: int = 1):
        self.noise_std = noise_std
        self.blur_kernel_size = blur_kernel_size
        self.attenuation = attenuation
        self.packet_loss_prob = packet_loss_prob
        self.redundancy_factor = redundancy_factor

    def _blur(self, x: torch.Tensor) -> torch.Tensor:
        if self.blur_kernel_size <= 1:
            return x
        kernel = torch.ones((1, 1, self.blur_kernel_size, self.blur_kernel_size), device=x.device)
        kernel = kernel / kernel.numel()
        kernel = kernel.repeat(x.size(1), 1, 1, 1)
        return F.conv2d(x, kernel, padding=self.blur_kernel_size // 2, groups=x.size(1))

    def _packet_loss(self, x: torch.Tensor) -> torch.Tensor:
        if self.packet_loss_prob <= 0:
            return x
        mask = torch.bernoulli(torch.full_like(x, 1.0 - self.packet_loss_prob))
        return x * mask

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        def transmit(sample: torch.Tensor) -> torch.Tensor:
            y = self.attenuation * sample
            y = self._blur(y)
            if self.noise_std > 0:
                y = y + self.noise_std * torch.randn_like(y)
            y = self._packet_loss(y)
            return y

        if self.redundancy_factor <= 1:
            return transmit(x)

        copies = [transmit(x) for _ in range(self.redundancy_factor)]
        return torch.stack(copies, dim=0).mean(dim=0)
