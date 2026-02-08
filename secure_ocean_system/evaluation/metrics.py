import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(img_a: np.ndarray, img_b: np.ndarray, data_range: float = 1.0) -> float:
    return float(peak_signal_noise_ratio(img_a, img_b, data_range=data_range))


def ssim(img_a: np.ndarray, img_b: np.ndarray, data_range: float = 1.0) -> float:
    return float(structural_similarity(img_a, img_b, channel_axis=-1, data_range=data_range))


def npcr(img_a: np.ndarray, img_b: np.ndarray) -> float:
    diff = img_a != img_b
    return float(np.mean(diff))


def uaci(img_a: np.ndarray, img_b: np.ndarray, data_range: float = 1.0) -> float:
    return float(np.mean(np.abs(img_a - img_b)) / data_range)


def entropy(img: np.ndarray) -> float:
    if img.dtype != np.uint8:
        img_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    else:
        img_u8 = img

    if img_u8.ndim == 3:
        gray = (0.2989 * img_u8[..., 0] + 0.5870 * img_u8[..., 1] + 0.1140 * img_u8[..., 2]).astype(np.uint8)
    else:
        gray = img_u8

    hist = np.bincount(gray.flatten(), minlength=256).astype(np.float64)
    prob = hist / np.sum(hist)
    prob = prob[prob > 0]
    return float(-np.sum(prob * np.log2(prob)))


def ber(img_a: np.ndarray, img_b: np.ndarray) -> float:
    if img_a.dtype != np.uint8:
        img_a = np.clip(img_a * 255.0, 0, 255).astype(np.uint8)
    if img_b.dtype != np.uint8:
        img_b = np.clip(img_b * 255.0, 0, 255).astype(np.uint8)

    bits_a = np.unpackbits(img_a.flatten())
    bits_b = np.unpackbits(img_b.flatten())
    return float(np.mean(bits_a != bits_b))
