from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass
class ModelConfig:
    image_size: int = 256
    base_channels: int = 32
    bottleneck_channels: int = 128
    skip_channels: Tuple[int, int, int] = (16, 16, 16)
    latent_channels: int = 0
    key_size_bits: int = 256
    key_embed_dim: int = 256
    key_scale: float = 0.1

    def __post_init__(self) -> None:
        if self.latent_channels == 0:
            self.latent_channels = self.bottleneck_channels + sum(self.skip_channels)


@dataclass
class ChannelConfig:
    noise_std: float = 0.02
    blur_kernel_size: int = 5
    attenuation: float = 0.9
    packet_loss_prob: float = 0.05
    redundancy_factor: int = 1


@dataclass
class TrainConfig:
    batch_size: int = 16
    epochs: int = 300
    learning_rate: float = 1e-4
    device: str = "auto"
    seed: int = 42
    num_workers: int = 2


def resolve_device(requested: str) -> torch.device:
    if not requested or requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested.startswith("cuda"):
        return torch.device(requested if torch.cuda.is_available() else "cpu")
    if requested == "mps":
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


@dataclass
class AttackConfig:
    enable_attacks: bool = True
    noise_std: float = 0.01
    dropout_prob: float = 0.05
    quantization_levels: int = 64
    blur_kernel_size: int = 3
    bit_flip_prob: float = 0.0
    block_dropout_size: int = 0


@dataclass
class AdversarialConfig:
    enable_adversarial: bool = True
    attacker_lr: float = 1e-4
    adv_weight: float = 0.1
