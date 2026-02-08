import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from secure_ocean_system.config import ModelConfig, TrainConfig
from secure_ocean_system.data_loader.datasets import PairedImageFolderDataset
from secure_ocean_system.losses import PerceptualLoss, ssim_torch
from secure_ocean_system.network.baselines import PlainAutoencoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train baseline autoencoder")
    parser.add_argument("--data-root", default="secure_ocean_system/data/processed")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--val-split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--lr", type=float, default=TrainConfig.learning_rate)
    parser.add_argument("--device", type=str, default=TrainConfig.device)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--num-workers", type=int, default=TrainConfig.num_workers)
    parser.add_argument("--save-path", type=str, default="checkpoints/plain_autoencoder.pt")
    parser.add_argument("--plot-path", type=str, default="reports/plain_training_curves.png")
    parser.add_argument("--log-path", type=str, default="reports/plain_training_log.json")
    parser.add_argument("--loss-alpha", type=float, default=1.0)
    parser.add_argument("--loss-beta", type=float, default=0.5)
    parser.add_argument("--loss-gamma", type=float, default=0.1)
    parser.add_argument("--early-stop-patience", type=int, default=25)
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = ModelConfig()
    base_dir = Path(args.data_root)
    raw_dir = base_dir / args.split / "raw"
    ref_dir = base_dir / args.split / "ref"
    val_raw_dir = base_dir / args.val_split / "raw"
    val_ref_dir = base_dir / args.val_split / "ref"

    dataset = PairedImageFolderDataset(str(raw_dir), str(ref_dir), image_size=cfg.image_size)
    val_dataset = PairedImageFolderDataset(str(val_raw_dir), str(val_ref_dir), image_size=cfg.image_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, drop_last=False)

    model = PlainAutoencoder(
        base_channels=cfg.base_channels,
        bottleneck_channels=cfg.bottleneck_channels,
        skip_channels=cfg.skip_channels,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()
    perceptual_loss = PerceptualLoss().to(device)

    best_score = -float("inf")
    best_epoch = 0
    patience = 0

    history = {"train_loss": [], "val_loss": [], "val_psnr": [], "val_ssim": []}

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for raw_batch, ref_batch in loader:
            raw_batch = raw_batch.to(device)
            ref_batch = ref_batch.to(device)

            recon = model(raw_batch)
            mse_loss = loss_fn(recon, ref_batch)
            ssim_loss = 1.0 - ssim_torch(recon, ref_batch)
            perc_loss = perceptual_loss(recon, ref_batch)
            loss = (args.loss_alpha * mse_loss) + (args.loss_beta * ssim_loss) + (args.loss_gamma * perc_loss)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / max(1, len(loader))

        model.eval()
        val_loss = 0.0
        val_psnr = 0.0
        val_ssim = 0.0
        with torch.no_grad():
            for raw_batch, ref_batch in val_loader:
                raw_batch = raw_batch.to(device)
                ref_batch = ref_batch.to(device)
                recon = model(raw_batch)
                mse = loss_fn(recon, ref_batch)
                val_loss += mse.item()
                val_psnr += (10.0 * torch.log10(1.0 / (mse + 1e-8))).item()
                val_ssim += ssim_torch(recon, ref_batch).item()

        val_loss = val_loss / max(1, len(val_loader))
        val_psnr = val_psnr / max(1, len(val_loader))
        val_ssim = val_ssim / max(1, len(val_loader))

        score = val_psnr + (10.0 * val_ssim)
        if score > best_score + args.early_stop_min_delta:
            best_score = score
            best_epoch = epoch
            patience = 0
+            Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.save_path)
        else:
            patience += 1

        history["train_loss"].append(avg_loss)
        history["val_loss"].append(val_loss)
        history["val_psnr"].append(val_psnr)
        history["val_ssim"].append(val_ssim)

        print(f"Epoch {epoch:03d} | Loss {avg_loss:.6f} | Val PSNR {val_psnr:.2f} | Val SSIM {val_ssim:.4f}")
        if patience >= args.early_stop_patience:
            print(f"Early stopping at epoch {epoch}. Best epoch {best_epoch} with score {best_score:.3f}")
            break

    Path(args.log_path).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log_path).write_text(json.dumps({"history": history, "best_epoch": best_epoch}, indent=2))

    try:
        import matplotlib.pyplot as plt

        epochs = list(range(1, len(history["train_loss"]) + 1))
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, history["train_loss"], label="train_loss")
        plt.plot(epochs, history["val_loss"], label="val_loss")
        plt.plot(epochs, history["val_psnr"], label="val_psnr")
        plt.plot(epochs, history["val_ssim"], label="val_ssim")
        plt.xlabel("Epoch")
        plt.legend()
        plt.tight_layout()
        Path(args.plot_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.plot_path)
        plt.close()
    except Exception as exc:
        print(f"Plotting failed: {exc}")

    print(f"Saved best checkpoint to {args.save_path}")


if __name__ == "__main__":
    main()
