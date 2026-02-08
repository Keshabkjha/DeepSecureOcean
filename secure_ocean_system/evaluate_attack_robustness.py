import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from secure_ocean_system.config import AttackConfig, ModelConfig, TrainConfig
from secure_ocean_system.data_loader.datasets import PairedImageFolderDataset
from secure_ocean_system.evaluation.metrics import ber, entropy, npcr, psnr, ssim, uaci
from secure_ocean_system.network.secure_autoencoder import SecureAutoencoder
from secure_ocean_system.security.attacks import LatentAttackPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate attack robustness on test split")
    parser.add_argument("--data-root", default="secure_ocean_system/data/processed", help="Path to processed dataset root")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="Dataset split")
    parser.add_argument("--checkpoint", required=False, default=None, help="Path to model checkpoint")
    parser.add_argument("--device", type=str, default=TrainConfig.device)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-items", type=int, default=None)

    parser.add_argument("--attack-noise-std", type=float, default=AttackConfig.noise_std)
    parser.add_argument("--attack-dropout", type=float, default=AttackConfig.dropout_prob)
    parser.add_argument("--attack-quant-levels", type=int, default=AttackConfig.quantization_levels)
    parser.add_argument("--attack-blur", type=int, default=AttackConfig.blur_kernel_size)
    parser.add_argument("--attack-bit-flip", type=float, default=AttackConfig.bit_flip_prob)
    parser.add_argument("--attack-block-drop", type=int, default=AttackConfig.block_dropout_size)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    return parser.parse_args()


def to_numpy(img_t: torch.Tensor) -> np.ndarray:
    return img_t.detach().cpu().permute(1, 2, 0).numpy().clip(0, 1)


def accumulate_metrics(metrics: Dict[str, List[float]], ref: np.ndarray, recon: np.ndarray) -> None:
    metrics["psnr"].append(psnr(ref, recon))
    metrics["ssim"].append(ssim(ref, recon))
    metrics["npcr"].append(npcr(ref, recon))
    metrics["uaci"].append(uaci(ref, recon))
    metrics["entropy"].append(entropy(recon))
    metrics["ber"].append(ber(ref, recon))


def summarize(metrics: Dict[str, List[float]]) -> Dict[str, float]:
    return {k: float(np.mean(v)) if v else 0.0 for k, v in metrics.items()}


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    cfg = ModelConfig()
    base_dir = Path(args.data_root)
    raw_dir = base_dir / args.split / "raw"
    ref_dir = base_dir / args.split / "ref"

    if not raw_dir.exists() or not ref_dir.exists():
        raise FileNotFoundError("Split folders not found. Check dataset paths.")

    dataset = PairedImageFolderDataset(str(raw_dir), str(ref_dir), image_size=cfg.image_size, max_items=args.max_items)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, drop_last=False)

    model = SecureAutoencoder(latent_channels=cfg.latent_channels, key_scale=cfg.key_scale).to(device)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state)

    attack_pipeline = LatentAttackPipeline(
        AttackConfig(
            noise_std=args.attack_noise_std,
            dropout_prob=args.attack_dropout,
            quantization_levels=args.attack_quant_levels,
            blur_kernel_size=args.attack_blur,
            bit_flip_prob=args.attack_bit_flip,
            block_dropout_size=args.attack_block_drop,
        )
    )
    attack_generator = torch.Generator(device=device)
    attack_generator.manual_seed(args.seed)

    normal_metrics = {"psnr": [], "ssim": [], "npcr": [], "uaci": [], "entropy": [], "ber": []}
    attack_metrics = {"psnr": [], "ssim": [], "npcr": [], "uaci": [], "entropy": [], "ber": []}

    model.eval()
    with torch.no_grad():
        for raw_batch, ref_batch in loader:
            raw_batch = raw_batch.to(device)
            ref_batch = ref_batch.to(device)
            key = torch.randint(0, 255, (cfg.key_size_bits // 8,), dtype=torch.uint8).cpu().numpy().tobytes()

            recon_normal, _, _, _ = model(raw_batch, key)
            recon_attack, _, _, _ = model(
                raw_batch,
                key,
                attack_fn=lambda x: attack_pipeline(x, generator=attack_generator),
            )

            for idx in range(recon_normal.size(0)):
                ref_np = to_numpy(ref_batch[idx])
                normal_np = to_numpy(recon_normal[idx])
                attack_np = to_numpy(recon_attack[idx])

                accumulate_metrics(normal_metrics, ref_np, normal_np)
                accumulate_metrics(attack_metrics, ref_np, attack_np)

    normal_summary = summarize(normal_metrics)
    attack_summary = summarize(attack_metrics)

    print("Attack Robustness Evaluation")
    print(f"Split: {args.split} | Total samples: {len(dataset)}")
    print("\nNormal decoding metrics:")
    for k, v in normal_summary.items():
        print(f"  {k.upper()}: {v:.4f}")

    print("\nUnder attack metrics:")
    for k, v in attack_summary.items():
        print(f"  {k.upper()}: {v:.4f}")


if __name__ == "__main__":
    main()
