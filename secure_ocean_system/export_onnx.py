import argparse
from pathlib import Path

import torch

from secure_ocean_system.config import ModelConfig
from secure_ocean_system.network.secure_autoencoder import SecureAutoencoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export encoder/decoder to ONNX")
    parser.add_argument("--checkpoint", required=False, default=None, help="Path to model checkpoint")
    parser.add_argument("--output-dir", default="exports/onnx")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    cfg = ModelConfig()

    model = SecureAutoencoder(latent_channels=cfg.latent_channels, key_scale=cfg.key_scale).to(device)
    model.eval()
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dummy = torch.randn(1, 3, cfg.image_size, cfg.image_size, device=device)
    encoder_path = out_dir / "encoder.onnx"
    decoder_path = out_dir / "decoder.onnx"

    torch.onnx.export(
        model.encoder,
        dummy,
        encoder_path,
        input_names=["image"],
        output_names=["latent"],
        opset_version=17,
    )

    latent_dummy = model.encoder(dummy)
    torch.onnx.export(
        model.decoder,
        latent_dummy,
        decoder_path,
        input_names=["latent"],
        output_names=["reconstruction"],
        opset_version=17,
    )

    print(f"Saved encoder to {encoder_path}")
    print(f"Saved decoder to {decoder_path}")


if __name__ == "__main__":
    main()
