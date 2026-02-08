from dataclasses import dataclass

import torch

from secure_ocean_system.decoder.model import SecureDecoder
from secure_ocean_system.security.key_embed import decrypt_latent


@dataclass
class ReceiverOutput:
    reconstructed: torch.Tensor


def run_receiver(decoder: SecureDecoder, encrypted: torch.Tensor, key: bytes, key_scale: float = 0.1) -> ReceiverOutput:
    decoder.eval()
    with torch.no_grad():
        decrypted = decrypt_latent(encrypted, key, scale=key_scale)
        recon = decoder(decrypted)
    return ReceiverOutput(reconstructed=recon)
