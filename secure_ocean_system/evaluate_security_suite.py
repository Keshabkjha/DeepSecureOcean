import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from secure_ocean_system.config import AttackConfig, ModelConfig, TrainConfig
from secure_ocean_system.data_loader.datasets import PairedImageFolderDataset
from secure_ocean_system.evaluation.metrics import ber, entropy, npcr, psnr, ssim, uaci
from secure_ocean_system.evaluation.nist_tests import nist_summary
from secure_ocean_system.network.secure_autoencoder import SecureAutoencoder
from secure_ocean_system.security.attacks import LatentAttackPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Security suite evaluation")
    parser.add_argument("--data-root", default="secure_ocean_system/data/processed", help="Path to processed dataset root")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="Dataset split")
    parser.add_argument("--checkpoint", required=False, default=None, help="Path to model checkpoint")
    parser.add_argument("--device", type=str, default=TrainConfig.device)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)

    parser.add_argument("--attack-noise-std", type=float, default=AttackConfig.noise_std)
    parser.add_argument("--attack-dropout", type=float, default=AttackConfig.dropout_prob)
    parser.add_argument("--attack-quant-levels", type=int, default=AttackConfig.quantization_levels)
    parser.add_argument("--attack-blur", type=int, default=AttackConfig.blur_kernel_size)
    parser.add_argument("--attack-bit-flip", type=float, default=AttackConfig.bit_flip_prob)
    parser.add_argument("--attack-block-drop", type=int, default=AttackConfig.block_dropout_size)
    parser.add_argument("--wrong-key", action="store_true", help="Evaluate wrong-key decoding")
    parser.add_argument("--report-json", type=str, default=None, help="Optional path to save JSON report")
    parser.add_argument("--report-csv", type=str, default=None, help="Optional path to save CSV report")
    parser.add_argument("--save-images", type=int, default=0, help="Save qualitative images (count)")
    parser.add_argument("--image-dir", type=str, default="reports/qualitative")

    return parser.parse_args()


def to_numpy(img_t: torch.Tensor) -> np.ndarray:
    return img_t.detach().cpu().permute(1, 2, 0).numpy().clip(0, 1)


def save_image(img: np.ndarray, path: Path) -> None:
    img_u8 = (img * 255.0).round().astype(np.uint8)
    Image.fromarray(img_u8).save(path)


def accumulate(metrics: Dict[str, List[float]], ref: np.ndarray, recon: np.ndarray) -> None:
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
    wrong_key_metrics = {"psnr": [], "ssim": [], "npcr": [], "uaci": [], "entropy": [], "ber": []}

    nist_normal = []
    nist_attack = []

    model.eval()
    start_time = time.perf_counter()
    total_samples = 0

    image_dir = Path(args.image_dir)
    if args.save_images > 0:
        image_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for raw_batch, ref_batch in loader:
            raw_batch = raw_batch.to(device)
            ref_batch = ref_batch.to(device)
            key = torch.randint(0, 255, (cfg.key_size_bits // 8,), dtype=torch.uint8).cpu().numpy().tobytes()

            recon_normal, encrypted, _, _ = model(raw_batch, key)
            recon_attack, encrypted_attack, _, _ = model(
                raw_batch,
                key,
                attack_fn=lambda x: attack_pipeline(x, generator=attack_generator),
            )
            if args.wrong_key:
                wrong_key = torch.randint(0, 255, (cfg.key_size_bits // 8,), dtype=torch.uint8).cpu().numpy().tobytes()
                recon_wrong, _, _, _ = model(raw_batch, key, key_decrypt=wrong_key)

            for idx in range(recon_normal.size(0)):
                ref_np = to_numpy(ref_batch[idx])
                normal_np = to_numpy(recon_normal[idx])
                attack_np = to_numpy(recon_attack[idx])

                accumulate(normal_metrics, ref_np, normal_np)
                accumulate(attack_metrics, ref_np, attack_np)
                if args.wrong_key:
                    wrong_np = to_numpy(recon_wrong[idx])
                    accumulate(wrong_key_metrics, ref_np, wrong_np)

                if args.save_images > 0:
                    sample_id = total_samples + idx
                    if sample_id < args.save_images:
                        save_image(ref_np, image_dir / f"{sample_id:04d}_ref.png")
                        save_image(normal_np, image_dir / f"{sample_id:04d}_normal.png")
                        save_image(attack_np, image_dir / f"{sample_id:04d}_attack.png")
                        if args.wrong_key:
                            save_image(wrong_np, image_dir / f"{sample_id:04d}_wrong.png")

            nist_normal.append(nist_summary(encrypted.cpu().numpy()))
            nist_attack.append(nist_summary(encrypted_attack.cpu().numpy()))

            total_samples += raw_batch.size(0)

    elapsed = time.perf_counter() - start_time
    fps = total_samples / elapsed if elapsed > 0 else 0.0

    def avg_nist(records: List[dict]) -> dict:
        if not records:
            return {}
        keys = records[0].keys()
        return {k: float(np.mean([r[k] for r in records])) for k in keys}

    normal_summary = summarize(normal_metrics)
    attack_summary = summarize(attack_metrics)
    wrong_summary = summarize(wrong_key_metrics) if args.wrong_key else {}

    print("Security Suite Evaluation")
    print(f"Split: {args.split} | Total samples: {len(dataset)}")
    print(f"Latency: {elapsed:.3f}s | Throughput: {fps:.2f} images/s")

    print("\nNormal decoding metrics:")
    for k, v in normal_summary.items():
        print(f"  {k.upper()}: {v:.4f}")

    print("\nUnder attack metrics:")
    for k, v in attack_summary.items():
        print(f"  {k.upper()}: {v:.4f}")

    if args.wrong_key:
        print("\nWrong-key decoding metrics:")
        for k, v in wrong_summary.items():
            print(f"  {k.upper()}: {v:.4f}")

    print("\nNIST-style summaries (encrypted latent):")
    normal_nist = avg_nist(nist_normal)
    attack_nist = avg_nist(nist_attack)
    print("  Normal:")
    for k, v in normal_nist.items():
        print(f"    {k}: {v:.6f}")
    print("  Under attack:")
    for k, v in attack_nist.items():
        print(f"    {k}: {v:.6f}")

    if args.report_json:
        report = {
            "data_root": str(base_dir),
            "split": args.split,
            "total_samples": len(dataset),
            "latency_sec": elapsed,
            "throughput_fps": fps,
            "normal_metrics": normal_summary,
            "attack_metrics": attack_summary,
            "wrong_key_metrics": wrong_summary,
            "nist_normal": normal_nist,
            "nist_attack": attack_nist,
        }
        report_path = Path(args.report_json)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2))
        print(f"\nSaved report to {report_path}")

    if args.report_csv:
        rows = []
        def make_row(name: str, metrics: Dict[str, float], nist: Dict[str, float] | None = None) -> Dict[str, float | str]:
            row = {
                "data_root": str(base_dir),
                "split": args.split,
                "scenario": name,
                "total_samples": len(dataset),
                "latency_sec": elapsed,
                "throughput_fps": fps,
                "psnr": metrics.get("psnr", 0.0),
                "ssim": metrics.get("ssim", 0.0),
                "npcr": metrics.get("npcr", 0.0),
                "uaci": metrics.get("uaci", 0.0),
                "entropy": metrics.get("entropy", 0.0),
                "ber": metrics.get("ber", 0.0),
                "nist_monobit": (nist or {}).get("monobit_freq", 0.0),
                "nist_runs": (nist or {}).get("runs_ratio", 0.0),
                "nist_block": (nist or {}).get("block_freq", 0.0),
            }
            return row

        rows.append(make_row("normal", normal_summary, normal_nist))
        rows.append(make_row("attack", attack_summary, attack_nist))
        if args.wrong_key:
            rows.append(make_row("wrong_key", wrong_summary, None))

        csv_path = Path(args.report_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved CSV report to {csv_path}")


if __name__ == "__main__":
    main()
