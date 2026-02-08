from __future__ import annotations

import numpy as np


def _to_bits(data: np.ndarray) -> np.ndarray:
    if data.dtype != np.uint8:
        data = np.clip(data * 255.0, 0, 255).astype(np.uint8)
    return np.unpackbits(data.flatten())


def monobit_frequency(bits: np.ndarray) -> float:
    n = len(bits)
    if n == 0:
        return 0.0
    ones = np.sum(bits)
    return abs(ones - (n - ones)) / n


def runs_test(bits: np.ndarray) -> float:
    n = len(bits)
    if n < 2:
        return 0.0
    runs = 1 + np.sum(bits[1:] != bits[:-1])
    return runs / n


def block_frequency(bits: np.ndarray, block_size: int = 128) -> float:
    n = len(bits)
    if n == 0:
        return 0.0
    blocks = n // block_size
    if blocks == 0:
        return monobit_frequency(bits)
    bits = bits[: blocks * block_size]
    blocks_bits = bits.reshape(blocks, block_size)
    proportions = np.mean(blocks_bits, axis=1)
    return float(np.mean(np.abs(proportions - 0.5)))


def nist_summary(data: np.ndarray) -> dict:
    bits = _to_bits(data)
    return {
        "monobit_freq": float(monobit_frequency(bits)),
        "runs_ratio": float(runs_test(bits)),
        "block_freq": float(block_frequency(bits)),
        "total_bits": int(len(bits)),
    }
