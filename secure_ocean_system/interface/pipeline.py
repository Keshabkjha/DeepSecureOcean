from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from secure_ocean_system.interface.buffer import ReceiverBuffer
from secure_ocean_system.interface.packetizer import PacketizedTensor, apply_packet_loss, packetize_tensor, reassemble_tensor
from secure_ocean_system.network.secure_autoencoder import SecureAutoencoder
from secure_ocean_system.security.key_embed import decrypt_latent, encrypt_latent


@dataclass
class TransmissionResult:
    reconstructed: torch.Tensor
    packet_loss_rate: float


def transmit_with_packetization(
    model: SecureAutoencoder,
    image: torch.Tensor,
    key: bytes,
    packet_size: int = 2048,
    packet_loss_prob: float = 0.05,
    generator: Optional[torch.Generator] = None,
) -> TransmissionResult:
    model.eval()
    with torch.no_grad():
        latent = model.encoder(image)
        encrypted = encrypt_latent(latent, key, scale=model.key_scale)
        transmitted = model.channel(encrypted)

        packetized: PacketizedTensor = packetize_tensor(transmitted, packet_size=packet_size)
        received_packets = apply_packet_loss(packetized.packets, packet_loss_prob, generator=generator)

        buffer = ReceiverBuffer()
        buffer.extend(received_packets)
        assembled = reassemble_tensor(packetized, buffer.pop_all_sorted())

        decrypted = decrypt_latent(assembled, key, scale=model.key_scale)
        recon = model.decoder(decrypted)

    loss_rate = 1.0 - (len(received_packets) / max(1, len(packetized.packets)))
    return TransmissionResult(reconstructed=recon, packet_loss_rate=loss_rate)
