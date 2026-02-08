from dataclasses import dataclass
from typing import Tuple

import torch

from secure_ocean_system.network.secure_autoencoder import SecureAutoencoder


@dataclass
class SenderOutput:
    encrypted: torch.Tensor
    key: bytes


def run_sender(model: SecureAutoencoder, image: torch.Tensor, key: bytes) -> SenderOutput:
    model.eval()
    with torch.no_grad():
        _, encrypted, _, _ = model(image, key)
    return SenderOutput(encrypted=encrypted, key=key)
