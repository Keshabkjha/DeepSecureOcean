from typing import Callable, Tuple

import torch
from torch import nn

from secure_ocean_system.channel.simulator import UnderwaterChannelSimulator
from secure_ocean_system.decoder.model import SecureDecoder
from secure_ocean_system.encoder.model import SecureEncoder
from secure_ocean_system.security.key_embed import KeyIntegrationModule


class SecureAutoencoder(nn.Module):
    def __init__(
        self,
        latent_channels: int = 64,
        key_scale: float = 0.1,
        base_channels: int = 32,
        bottleneck_channels: int = 128,
        skip_channels: tuple[int, int, int] = (16, 16, 16),
        key_size_bits: int = 256,
        key_embed_dim: int = 256,
        key_mixing_config=None,
        channel: UnderwaterChannelSimulator | None = None,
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
        self.key_module = KeyIntegrationModule(
            channels=(base_channels, base_channels * 2, base_channels * 4, bottleneck_channels),
            latent_channels=latent_channels,
            key_size_bits=key_size_bits,
            embed_dim=key_embed_dim,
            config=key_mixing_config,
        )
        self.key_scale = key_scale
        self.channel = channel or UnderwaterChannelSimulator()

    def forward(
        self,
        x: torch.Tensor,
        key: bytes,
        key_decrypt: bytes | None = None,
        attack_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key_dec = key_decrypt or key
        x1, x2, x3, x4 = self.encoder(x)
        encrypted_feats, key_emb, inv_perms = self.key_module.encrypt_features((x1, x2, x3, x4), key)
        latent = self.encoder.build_latent(*encrypted_feats)
        encrypted, inv_perm_latent = self.key_module.encrypt_latent(latent, key, key_emb)
        transmitted = self.channel(encrypted)
        if attack_fn is not None:
            transmitted = attack_fn(transmitted)
        key_emb_dec = self.key_module.embed_key(key_dec, transmitted.device)
        decrypted = self.key_module.decrypt_latent(transmitted, key_dec, key_emb_dec, inv_perm_latent)
        recon = self.decoder(decrypted)
        return recon, encrypted, latent, transmitted
