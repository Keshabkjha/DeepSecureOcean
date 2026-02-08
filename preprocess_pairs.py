import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class PreprocessConfig:
    raw_dir: Path
    ref_dir: Path
    output_dir: Path
    image_size: int = 256
    seed: int = 42
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    enable_augmentation: bool = True
    gaussian_noise_std: float = 0.01


def list_image_pairs(raw_dir: Path, ref_dir: Path) -> List[Tuple[Path, Path]]:
    raw_files = {p.name: p for p in raw_dir.iterdir() if p.is_file()}
    ref_files = {p.name: p for p in ref_dir.iterdir() if p.is_file()}

    common_names = sorted(set(raw_files.keys()) & set(ref_files.keys()))
    pairs = [(raw_files[name], ref_files[name]) for name in common_names]
    return pairs


def safe_imread(path: Path) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    return img


def preprocess_image(img: np.ndarray, image_size: int) -> np.ndarray:
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
    return img


def apply_augmentation(raw_img: np.ndarray, ref_img: np.ndarray, rng: random.Random, noise_std: float) -> Tuple[np.ndarray, np.ndarray]:
    if rng.random() < 0.5:
        raw_img = np.fliplr(raw_img).copy()
        ref_img = np.fliplr(ref_img).copy()

    if noise_std > 0:
        noise_map = np.random.normal(0.0, noise_std, size=raw_img.shape).astype(np.float32)
        raw_img = np.clip(raw_img + noise_map, 0.0, 1.0)

    return raw_img, ref_img


def ensure_output_dirs(base_dir: Path) -> None:
    for split in ["train", "val", "test"]:
        for sub in ["raw", "ref"]:
            (base_dir / split / sub).mkdir(parents=True, exist_ok=True)


def save_image(img: np.ndarray, path: Path) -> None:
    img_u8 = (img * 255.0).round().astype(np.uint8)
    img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), img_bgr)


def split_pairs(pairs: List[Tuple[Path, Path]], rng: random.Random, train_ratio: float, val_ratio: float) -> Tuple[List, List, List]:
    pairs_shuffled = pairs[:]
    rng.shuffle(pairs_shuffled)

    total = len(pairs_shuffled)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train_pairs = pairs_shuffled[:train_end]
    val_pairs = pairs_shuffled[train_end:val_end]
    test_pairs = pairs_shuffled[val_end:]

    return train_pairs, val_pairs, test_pairs


def process_split(pairs: List[Tuple[Path, Path]], output_dir: Path, split: str, cfg: PreprocessConfig, rng: random.Random) -> int:
    processed = 0
    for raw_path, ref_path in pairs:
        raw_img = safe_imread(raw_path)
        ref_img = safe_imread(ref_path)
        if raw_img is None or ref_img is None:
            continue

        raw_img = preprocess_image(raw_img, cfg.image_size)
        ref_img = preprocess_image(ref_img, cfg.image_size)

        if cfg.enable_augmentation:
            raw_img, ref_img = apply_augmentation(raw_img, ref_img, rng, cfg.gaussian_noise_std)

        save_image(raw_img, output_dir / split / "raw" / raw_path.name)
        save_image(ref_img, output_dir / split / "ref" / ref_path.name)
        processed += 1

    return processed


def main() -> None:
    base_dir = Path(__file__).parent
    raw_root = base_dir / "secure_ocean_system" / "data" / "raw" / "UIEB"
    raw_dir = raw_root / "raw"
    if not raw_dir.exists():
        raw_dir = raw_root / "input"

    cfg = PreprocessConfig(
        raw_dir=raw_dir,
        ref_dir=raw_root / "reference",
        output_dir=base_dir / "secure_ocean_system" / "data" / "processed",
    )

    if not cfg.raw_dir.exists() or not cfg.ref_dir.exists():
        raise FileNotFoundError("Raw or reference directory not found. Check dataset paths.")

    pairs = list_image_pairs(cfg.raw_dir, cfg.ref_dir)
    if not pairs:
        raise RuntimeError("No paired images found. Check filename correspondence.")

    rng = random.Random(cfg.seed)
    ensure_output_dirs(cfg.output_dir)

    train_pairs, val_pairs, test_pairs = split_pairs(pairs, rng, cfg.train_ratio, cfg.val_ratio)

    processed_train = process_split(train_pairs, cfg.output_dir, "train", cfg, rng)
    processed_val = process_split(val_pairs, cfg.output_dir, "val", cfg, rng)
    processed_test = process_split(test_pairs, cfg.output_dir, "test", cfg, rng)

    total_processed = processed_train + processed_val + processed_test

    print("Preprocessing complete")
    print(f"Total images processed: {total_processed}")
    print(f"Train: {processed_train}")
    print(f"Val: {processed_val}")
    print(f"Test: {processed_test}")


if __name__ == "__main__":
    main()
