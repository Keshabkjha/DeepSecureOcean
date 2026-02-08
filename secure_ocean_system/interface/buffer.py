from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from secure_ocean_system.interface.packetizer import Packet


@dataclass
class ReceiverBuffer:
    packets: List[Packet] = field(default_factory=list)

    def push(self, packet: Packet) -> None:
        self.packets.append(packet)

    def extend(self, packets: List[Packet]) -> None:
        self.packets.extend(packets)

    def pop_all_sorted(self) -> List[Packet]:
        packets = sorted(self.packets, key=lambda p: p.index)
        self.packets.clear()
        return packets
