from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch


@dataclass
class Packet:
    index: int
    payload: torch.Tensor


@dataclass
class PacketizedTensor:
    shape: Tuple[int, ...]
    packets: List[Packet]
    packet_size: int


def packetize_tensor(tensor: torch.Tensor, packet_size: int) -> PacketizedTensor:
    flat = tensor.flatten()
    packets: List[Packet] = []
    total = flat.numel()
    for start in range(0, total, packet_size):
        end = min(start + packet_size, total)
        payload = flat[start:end].clone()
        packets.append(Packet(index=len(packets), payload=payload))
    return PacketizedTensor(shape=tuple(tensor.shape), packets=packets, packet_size=packet_size)


def apply_packet_loss(packets: List[Packet], loss_prob: float, generator: torch.Generator | None = None) -> List[Packet]:
    if loss_prob <= 0:
        return packets
    kept: List[Packet] = []
    for pkt in packets:
        keep = torch.rand((), generator=generator) > loss_prob
        if bool(keep):
            kept.append(pkt)
    return kept


def reassemble_tensor(packetized: PacketizedTensor, received_packets: List[Packet]) -> torch.Tensor:
    total = 1
    for dim in packetized.shape:
        total *= dim

    flat = torch.zeros(total, device=received_packets[0].payload.device if received_packets else "cpu")
    for pkt in received_packets:
        start = pkt.index * packetized.packet_size
        end = min(start + packetized.packet_size, total)
        flat[start:end] = pkt.payload[: end - start]
    return flat.view(packetized.shape)
