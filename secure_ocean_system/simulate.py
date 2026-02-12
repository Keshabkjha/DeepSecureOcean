import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from secure_ocean_system.config import ModelConfig, TrainConfig, resolve_device
from secure_ocean_system.decoder.model import SecureDecoder
from secure_ocean_system.network.secure_autoencoder import SecureAutoencoder
from secure_ocean_system.evaluation.metrics import psnr, ssim


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate secure underwater transmission")
    parser.add_argument("--image", required=True, help="Path to image file")
    parser.add_argument("--checkpoint", required=False, default=None, help="Path to model checkpoint")
    parser.add_argument("--device", type=str, default=TrainConfig.device)
    parser.add_argument("--output", type=str, default="output.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    cfg = ModelConfig()
    transform = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.ToTensor(),
    ])

    image = Image.open(args.image).convert("RGB")
    image_t = transform(image).unsqueeze(0).to(device)

    model = SecureAutoencoder(latent_channels=cfg.latent_channels, key_scale=cfg.key_scale).to(device)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state)

    key = torch.randint(0, 255, (cfg.key_size_bits // 8,), dtype=torch.uint8).cpu().numpy().tobytes()
    model.eval()
    with torch.no_grad():
        recon, _, _, _ = model(image_t, key)

    recon_np = recon.squeeze(0).permute(1, 2, 0).cpu().numpy().clip(0, 1)
    Image.fromarray((recon_np * 255).astype(np.uint8)).save(args.output)

    original_np = np.array(image.resize((cfg.image_size, cfg.image_size))).astype(np.float32) / 255.0
    print(f"PSNR: {psnr(original_np, recon_np):.2f}")
    print(f"SSIM: {ssim(original_np, recon_np):.4f}")
    print(f"Saved output to {Path(args.output)}")


if __name__ == "__main__":
    main()
