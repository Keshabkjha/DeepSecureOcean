from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Tuple

import torch
from torch import nn


def _seed_from_key(key: bytes) -> int:
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:8], "little")


def key_to_bits(key: bytes, key_size_bits: int = 256) -> torch.Tensor:
    if len(key) * 8 < key_size_bits:
        digest = hashlib.sha256(key).digest()
        key = key + digest
    key = key[: key_size_bits // 8]
    bits = torch.tensor(list(key), dtype=torch.uint8)
    bits = bits.unsqueeze(1).repeat(1, 8)
    shifts = torch.arange(7, -1, -1, dtype=torch.uint8)
    bits = ((bits >> shifts) & 1).flatten().float()
    return bits


def chaotic_sequence(key: bytes, length: int, device: torch.device, dtype: torch.dtype = torch.float32, r: float = 3.99) -> torch.Tensor:
    seed = _seed_from_key(key)
    x = ((seed % 10_000) + 1) / 10_001.0
    seq = torch.empty(length, device=device, dtype=dtype)
    val = torch.tensor(x, device=device, dtype=dtype)
    for i in range(length):
        val = r * val * (1.0 - val)
        seq[i] = val
    return seq


class KeyEmbeddingNet(nn.Module):
    def __init__(self, key_size_bits: int = 256, embed_dim: int = 256):
        super().__init__()
        self.key_size_bits = key_size_bits
        self.embed_dim = embed_dim
        self.net = nn.Sequential(
            nn.Linear(key_size_bits, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(self, key: bytes, device: torch.device) -> torch.Tensor:
        bits = key_to_bits(key, self.key_size_bits).to(device)
        return self.net(bits)


class KeyAttentionGate(nn.Module):
    def __init__(self, key_dim: int, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(key_dim, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
            nn.Sigmoid(),
        )

    def forward(self, key_emb: torch.Tensor) -> torch.Tensor:
        return self.net(key_emb)


class ChannelPermutation(nn.Module):
    def __init__(self, channels: int, key_dim: int):
        super().__init__()
        self.channels = channels
        self.perm_logits = nn.Parameter(torch.eye(channels))
        self.key_proj = nn.Linear(key_dim, channels)

    def _matrix(self, key_emb: torch.Tensor) -> torch.Tensor:
        key_bias = self.key_proj(key_emb).unsqueeze(1).repeat(1, self.channels, 1)
        logits = self.perm_logits.unsqueeze(0) + key_bias
        return torch.softmax(logits, dim=-1)

    def forward(self, x: torch.Tensor, key_emb: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        p = self._matrix(key_emb)
        x_flat = x.view(b, c, -1)
        y = torch.einsum("bck,bkn->bcn", p, x_flat)
        return y.view(b, c, h, w)

    def inverse(self, x: torch.Tensor, key_emb: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        p = self._matrix(key_emb).transpose(1, 2)
        x_flat = x.view(b, c, -1)
        y = torch.einsum("bck,bkn->bcn", p, x_flat)
        return y.view(b, c, h, w)


@dataclass
class KeyMixingConfig:
    chaos_scale: float = 0.15
    attention_eps: float = 1e-4
    use_chaos: bool = True
    use_attention: bool = True
    use_channel_perm: bool = True
    use_spatial_perm: bool = True


class KeyMixingBlock(nn.Module):
    def __init__(self, channels: int, key_dim: int, config: KeyMixingConfig | None = None):
        super().__init__()
        self.channels = channels
        self.config = config or KeyMixingConfig()
        self.attn = KeyAttentionGate(key_dim, channels)
        self.perm = ChannelPermutation(channels, key_dim)
        self.scale_proj = nn.Sequential(
            nn.Linear(key_dim, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
            nn.Sigmoid(),
        )

    def _permute_spatial(self, x: torch.Tensor, key: bytes) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        n = h * w
        generator = torch.Generator(device=x.device)
        generator.manual_seed(_seed_from_key(key))
        perm = torch.randperm(n, generator=generator, device=x.device)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(n, device=x.device)
        x_flat = x.view(b, c, n)
        return x_flat[:, :, perm].view(b, c, h, w), inv

    def _unpermute_spatial(self, x: torch.Tensor, inv_perm: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        x_flat = x.view(b, c, n)
        return x_flat[:, :, inv_perm].view(b, c, h, w)

    def encrypt(self, x: torch.Tensor, key: bytes, key_emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if key_emb.dim() == 1:
            key_emb = key_emb.unsqueeze(0).repeat(x.size(0), 1)
        if self.config.use_spatial_perm:
            x, inv_perm = self._permute_spatial(x, key)
        else:
            inv_perm = torch.arange(x.shape[-2] * x.shape[-1], device=x.device)

        if self.config.use_channel_perm:
            x = self.perm(x, key_emb)

        if self.config.use_chaos:
            chaos = chaotic_sequence(key, x.shape[-2] * x.shape[-1], x.device, x.dtype).view(1, 1, x.shape[-2], x.shape[-1])
            scale = self.scale_proj(key_emb).view(x.size(0), -1, 1, 1)
            x = x + (scale * chaos * self.config.chaos_scale)

        if self.config.use_attention:
            gate = self.attn(key_emb).view(x.size(0), -1, 1, 1)
            x = x * gate
        return x, inv_perm

    def decrypt(self, x: torch.Tensor, key: bytes, key_emb: torch.Tensor, inv_perm: torch.Tensor) -> torch.Tensor:
        if key_emb.dim() == 1:
            key_emb = key_emb.unsqueeze(0).repeat(x.size(0), 1)
        if self.config.use_attention:
            gate = self.attn(key_emb).view(x.size(0), -1, 1, 1)
            x = x / (gate + self.config.attention_eps)

        if self.config.use_chaos:
            chaos = chaotic_sequence(key, x.shape[-2] * x.shape[-1], x.device, x.dtype).view(1, 1, x.shape[-2], x.shape[-1])
            scale = self.scale_proj(key_emb).view(x.size(0), -1, 1, 1)
            x = x - (scale * chaos * self.config.chaos_scale)

        if self.config.use_channel_perm:
            x = self.perm.inverse(x, key_emb)
        if self.config.use_spatial_perm:
            x = self._unpermute_spatial(x, inv_perm)
        return x


class KeyIntegrationModule(nn.Module):
    def __init__(
        self,
        channels: Tuple[int, ...],
        latent_channels: int,
        key_size_bits: int = 256,
        embed_dim: int = 256,
        config: KeyMixingConfig | None = None,
    ):
        super().__init__()
        self.key_embed = KeyEmbeddingNet(key_size_bits=key_size_bits, embed_dim=embed_dim)
        config = config or KeyMixingConfig()
        self.blocks = nn.ModuleList([KeyMixingBlock(ch, embed_dim, config=config) for ch in channels])
        self.latent_block = KeyMixingBlock(latent_channels, embed_dim, config=config)

    def embed_key(self, key: bytes, device: torch.device) -> torch.Tensor:
        return self.key_embed(key, device)

    def encrypt_features(self, features: Tuple[torch.Tensor, ...], key: bytes) -> Tuple[Tuple[torch.Tensor, ...], torch.Tensor, Tuple[torch.Tensor, ...]]:
        key_emb = self.embed_key(key, features[0].device)
        encrypted = []
        inv_perms = []
        for feat, block in zip(features, self.blocks):
            enc, inv_perm = block.encrypt(feat, key, key_emb)
            encrypted.append(enc)
            inv_perms.append(inv_perm)
        return tuple(encrypted), key_emb, tuple(inv_perms)

    def decrypt_features(self, features: Tuple[torch.Tensor, ...], key: bytes, key_emb: torch.Tensor, inv_perms: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
        decrypted = []
        for feat, block, inv_perm in zip(features, self.blocks, inv_perms):
            dec = block.decrypt(feat, key, key_emb, inv_perm)
            decrypted.append(dec)
        return tuple(decrypted)

    def encrypt_latent(self, latent: torch.Tensor, key: bytes, key_emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.latent_block.encrypt(latent, key, key_emb)

    def decrypt_latent(self, latent: torch.Tensor, key: bytes, key_emb: torch.Tensor, inv_perm: torch.Tensor) -> torch.Tensor:
        return self.latent_block.decrypt(latent, key, key_emb, inv_perm)
