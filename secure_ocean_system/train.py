import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from secure_ocean_system.config import AdversarialConfig, AttackConfig, ChannelConfig, ModelConfig, TrainConfig, resolve_device
from secure_ocean_system.data_loader.datasets import PairedImageFolderDataset
from secure_ocean_system.losses import PerceptualLoss, correlation_loss, entropy_loss, histogram_flatten_loss, ssim_torch
from secure_ocean_system.network.secure_autoencoder import SecureAutoencoder
from secure_ocean_system.security.attacker import LatentAttacker
from secure_ocean_system.security.attacks import LatentAttackPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train secure underwater transmission model")
    parser.add_argument("--config", default=None, help="Path to YAML config (optional)")
    parser.add_argument("--data-root", default="secure_ocean_system/data/processed", help="Path to processed dataset root")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"], help="Dataset split")
    parser.add_argument("--raw-dir", default=None, help="Override path to raw images")
    parser.add_argument("--ref-dir", default=None, help="Override path to reference images")
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--lr", type=float, default=TrainConfig.learning_rate)
    parser.add_argument("--device", type=str, default=TrainConfig.device)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--num-workers", type=int, default=TrainConfig.num_workers)
    parser.add_argument("--save-path", type=str, default="checkpoints/secure_autoencoder.pt")
    parser.add_argument("--val-split", default="val", choices=["train", "val", "test"], help="Validation split")
    parser.add_argument("--early-stop-patience", type=int, default=25)
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-3)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--mixed-precision", action="store_true", default=True)
    parser.add_argument("--no-mixed-precision", action="store_true", help="Disable mixed precision")
    parser.add_argument("--loss-alpha", type=float, default=1.0)
    parser.add_argument("--loss-beta", type=float, default=0.5)
    parser.add_argument("--loss-gamma", type=float, default=0.1)
    parser.add_argument("--wrong-key-weight", type=float, default=0.25)
    parser.add_argument("--entropy-weight", type=float, default=0.05)
    parser.add_argument("--hist-weight", type=float, default=0.05)
    parser.add_argument("--corr-weight", type=float, default=0.05)
    parser.add_argument("--key-rotate-steps", type=int, default=250)
    parser.add_argument("--no-chaos", action="store_true", help="Disable chaotic diffusion")
    parser.add_argument("--no-attention", action="store_true", help="Disable key attention")
    parser.add_argument("--no-channel-perm", action="store_true", help="Disable channel permutation")
    parser.add_argument("--no-spatial-perm", action="store_true", help="Disable spatial permutation")
    parser.add_argument("--no-channel", action="store_true", help="Disable channel simulation")
    parser.add_argument("--noise-start", type=float, default=0.005)
    parser.add_argument("--noise-end", type=float, default=ChannelConfig.noise_std)
    parser.add_argument("--noise-warmup-epochs", type=int, default=50)
    parser.add_argument("--redundancy-factor", type=int, default=ChannelConfig.redundancy_factor)
    parser.add_argument("--scheduler", type=str, default="plateau", choices=["plateau", "cosine"])
    parser.add_argument("--plot-path", type=str, default="reports/training_curves.png")
    parser.add_argument("--log-path", type=str, default="reports/training_log.json")
    parser.add_argument("--enable-attacks", action="store_true", default=AttackConfig.enable_attacks)
    parser.add_argument("--disable-attacks", action="store_true", help="Disable attack simulation")
    parser.add_argument("--attack-noise-std", type=float, default=AttackConfig.noise_std)
    parser.add_argument("--attack-dropout", type=float, default=AttackConfig.dropout_prob)
    parser.add_argument("--attack-quant-levels", type=int, default=AttackConfig.quantization_levels)
    parser.add_argument("--attack-blur", type=int, default=AttackConfig.blur_kernel_size)
    parser.add_argument("--attack-bit-flip", type=float, default=AttackConfig.bit_flip_prob)
    parser.add_argument("--attack-block-drop", type=int, default=AttackConfig.block_dropout_size)
    parser.add_argument("--enable-adversarial", action="store_true", default=AdversarialConfig.enable_adversarial)
    parser.add_argument("--disable-adversarial", action="store_true", help="Disable adversarial attacker")
    parser.add_argument("--attacker-lr", type=float, default=AdversarialConfig.attacker_lr)
    parser.add_argument("--adv-weight", type=float, default=AdversarialConfig.adv_weight)
    parser.add_argument("--image-size", type=int, default=None, help="Override image size (e.g., 128)")
    parser.add_argument("--base-channels", type=int, default=None, help="Override base channels")
    parser.add_argument("--bottleneck-channels", type=int, default=None, help="Override bottleneck channels")
    parser.add_argument("--skip-channels", type=str, default=None, help="Comma-separated skip channels, e.g. 8,8,8")
    return parser.parse_args()


def apply_config_overrides(args: argparse.Namespace) -> argparse.Namespace:
    if not args.config:
        return args
    try:
        import yaml
    except Exception as exc:
        raise ImportError("PyYAML is required for --config") from exc

    config_path = Path(args.config)
    data = yaml.safe_load(config_path.read_text()) or {}

    def update_from(section: str, mapping: dict) -> None:
        block = data.get(section, {})
        for key, value in block.items():
            if key in mapping:
                setattr(args, mapping[key], value)

    update_from("paths", {
        "data_root": "data_root",
        "save_path": "save_path",
        "plot_path": "plot_path",
        "log_path": "log_path",
    })
    update_from("project", {
        "seed": "seed",
    })
    update_from("train", {
        "epochs": "epochs",
        "batch_size": "batch_size",
        "learning_rate": "lr",
        "device": "device",
        "early_stop_patience": "early_stop_patience",
        "early_stop_min_delta": "early_stop_min_delta",
        "clip_grad": "clip_grad",
        "mixed_precision": "mixed_precision",
        "loss_alpha": "loss_alpha",
        "loss_beta": "loss_beta",
        "loss_gamma": "loss_gamma",
        "wrong_key_weight": "wrong_key_weight",
        "entropy_weight": "entropy_weight",
        "hist_weight": "hist_weight",
        "corr_weight": "corr_weight",
        "key_rotate_steps": "key_rotate_steps",
        "noise_start": "noise_start",
        "noise_end": "noise_end",
        "noise_warmup_epochs": "noise_warmup_epochs",
        "redundancy_factor": "redundancy_factor",
        "scheduler": "scheduler",
        "enable_attacks": "enable_attacks",
        "enable_adversarial": "enable_adversarial",
    })
    security = data.get("security", {})
    if security.get("use_chaos", True) is False:
        args.no_chaos = True
    if security.get("use_attention", True) is False:
        args.no_attention = True
    if security.get("use_channel_perm", True) is False:
        args.no_channel_perm = True
    if security.get("use_spatial_perm", True) is False:
        args.no_spatial_perm = True
    if security.get("no_channel", False) is True:
        args.no_channel = True

    return args


def main() -> None:
    args = apply_config_overrides(parse_args())
    if args.disable_attacks:
        args.enable_attacks = False
    if args.disable_adversarial:
        args.enable_adversarial = False
    if args.no_mixed_precision:
        args.mixed_precision = False
    device = resolve_device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    model_cfg = ModelConfig()
    overrides = False
    if args.image_size:
        model_cfg.image_size = args.image_size
        overrides = True
    if args.base_channels:
        model_cfg.base_channels = args.base_channels
        overrides = True
    if args.bottleneck_channels:
        model_cfg.bottleneck_channels = args.bottleneck_channels
        overrides = True
    if args.skip_channels:
        parts = [int(p.strip()) for p in args.skip_channels.split(",") if p.strip()]
        if len(parts) != 3:
            raise ValueError("--skip-channels must have 3 comma-separated values")
        model_cfg.skip_channels = tuple(parts)
        overrides = True
    if overrides:
        model_cfg.latent_channels = 0
    model_cfg.__post_init__()
    channel_cfg = ChannelConfig()

    base_dir = Path(args.data_root)
    raw_dir = Path(args.raw_dir) if args.raw_dir else base_dir / args.split / "raw"
    ref_dir = Path(args.ref_dir) if args.ref_dir else base_dir / args.split / "ref"
    val_raw_dir = base_dir / args.val_split / "raw"
    val_ref_dir = base_dir / args.val_split / "ref"

    if not raw_dir.exists() or not ref_dir.exists():
        raise FileNotFoundError("Raw or reference split folder not found. Check dataset paths.")

    dataset = PairedImageFolderDataset(str(raw_dir), str(ref_dir), image_size=model_cfg.image_size)
    val_dataset = PairedImageFolderDataset(str(val_raw_dir), str(val_ref_dir), image_size=model_cfg.image_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, drop_last=False)

    from secure_ocean_system.security.key_embed import KeyMixingConfig

    key_config = KeyMixingConfig(
        use_chaos=not args.no_chaos,
        use_attention=not args.no_attention,
        use_channel_perm=not args.no_channel_perm,
        use_spatial_perm=not args.no_spatial_perm,
    )

    model = SecureAutoencoder(
        latent_channels=model_cfg.latent_channels,
        key_scale=model_cfg.key_scale,
        base_channels=model_cfg.base_channels,
        bottleneck_channels=model_cfg.bottleneck_channels,
        skip_channels=model_cfg.skip_channels,
        key_size_bits=model_cfg.key_size_bits,
        key_embed_dim=model_cfg.key_embed_dim,
        key_mixing_config=key_config,
    ).to(device)
    if not args.no_channel:
        model.channel.noise_std = channel_cfg.noise_std
        model.channel.blur_kernel_size = channel_cfg.blur_kernel_size
        model.channel.attenuation = channel_cfg.attenuation
        model.channel.packet_loss_prob = channel_cfg.packet_loss_prob
        model.channel.redundancy_factor = args.redundancy_factor

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()
    perceptual_loss = PerceptualLoss().to(device)

    if args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=10)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    attack_pipeline = None
    attack_generator = None
    if args.enable_attacks:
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

    attacker = None
    attacker_optimizer = None
    if args.enable_adversarial:
        attacker = LatentAttacker(latent_channels=model_cfg.latent_channels).to(device)
        attacker_optimizer = torch.optim.Adam(attacker.parameters(), lr=args.attacker_lr)

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    plot_path = Path(args.plot_path)
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    scaler = torch.amp.GradScaler("cuda", enabled=(args.mixed_precision and device.type == "cuda"))

    best_score = -float("inf")
    best_epoch = 0
    patience = 0

    history = {"train_loss": [], "val_loss": [], "val_psnr": [], "val_ssim": []}

    config_dump = {
        "args": vars(args),
        "model": {
            "base_channels": model_cfg.base_channels,
            "bottleneck_channels": model_cfg.bottleneck_channels,
            "skip_channels": model_cfg.skip_channels,
            "latent_channels": model_cfg.latent_channels,
        },
    }
    (save_path.with_suffix(".config.json")).write_text(json.dumps(config_dump, indent=2))

    key_size_bytes = model_cfg.key_size_bits // 8
    key_counter = 0
    session_key = torch.randint(0, 255, (key_size_bytes,), dtype=torch.uint8).cpu().numpy().tobytes()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_attacker = 0.0

        if args.no_channel:
            model.channel.noise_std = 0.0
        elif args.noise_warmup_epochs > 0:
            progress = min(1.0, epoch / args.noise_warmup_epochs)
            model.channel.noise_std = args.noise_start + (args.noise_end - args.noise_start) * progress
        else:
            model.channel.noise_std = args.noise_end

        for batch in loader:
            raw_batch, ref_batch = batch
            raw_batch = raw_batch.to(device)
            ref_batch = ref_batch.to(device)
            if args.key_rotate_steps <= 0 or key_counter % args.key_rotate_steps == 0:
                session_key = torch.randint(0, 255, (key_size_bytes,), dtype=torch.uint8).cpu().numpy().tobytes()
            key = session_key
            wrong_key = torch.randint(0, 255, (key_size_bytes,), dtype=torch.uint8).cpu().numpy().tobytes()
            key_counter += 1
            attack_fn = None
            if attack_pipeline is not None:
                attack_fn = lambda x: attack_pipeline(x, generator=attack_generator)

            with torch.amp.autocast("cuda", enabled=(args.mixed_precision and device.type == "cuda")):
                recon, encrypted, _, transmitted = model(raw_batch, key, attack_fn=attack_fn)
                recon_wrong, _, _, _ = model(raw_batch, key, key_decrypt=wrong_key, attack_fn=attack_fn)
                mse_loss = loss_fn(recon, ref_batch)
                ssim_loss = 1.0 - ssim_torch(recon, ref_batch)
                perc_loss = perceptual_loss(recon, ref_batch)
                wrong_key_loss = -loss_fn(recon_wrong, ref_batch)
                entropy_reg = entropy_loss(encrypted)
                hist_reg = histogram_flatten_loss(encrypted)
                corr_reg = correlation_loss(encrypted)
                recon_loss = (args.loss_alpha * mse_loss) + (args.loss_beta * ssim_loss) + (args.loss_gamma * perc_loss)
                recon_loss = recon_loss + (args.wrong_key_weight * wrong_key_loss)
                recon_loss = recon_loss + (args.entropy_weight * entropy_reg)
                recon_loss = recon_loss + (args.hist_weight * hist_reg)
                recon_loss = recon_loss + (args.corr_weight * corr_reg)

            if attacker is not None and attacker_optimizer is not None:
                attacker_optimizer.zero_grad()
                attacker_recon = attacker(transmitted.detach())
                if attacker_recon.shape[-2:] != ref_batch.shape[-2:]:
                    attacker_recon = torch.nn.functional.interpolate(
                        attacker_recon,
                        size=ref_batch.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                attacker_loss = loss_fn(attacker_recon, ref_batch)
                attacker_loss.backward()
                attacker_optimizer.step()
                running_attacker += attacker_loss.item()

            optimizer.zero_grad()
            if attacker is not None:
                for param in attacker.parameters():
                    param.requires_grad = False
                attacker_recon_for_model = attacker(transmitted)
                if attacker_recon_for_model.shape[-2:] != ref_batch.shape[-2:]:
                    attacker_recon_for_model = torch.nn.functional.interpolate(
                        attacker_recon_for_model,
                        size=ref_batch.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                privacy_loss = loss_fn(attacker_recon_for_model, ref_batch)
                for param in attacker.parameters():
                    param.requires_grad = True
                loss = recon_loss - (args.adv_weight * privacy_loss)
            else:
                loss = recon_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()

        avg_loss = running_loss / max(1, len(loader))
        avg_attacker = running_attacker / max(1, len(loader)) if attacker is not None else 0.0

        model.eval()
        val_loss = 0.0
        val_psnr = 0.0
        val_ssim = 0.0
        with torch.no_grad():
            for raw_batch, ref_batch in val_loader:
                raw_batch = raw_batch.to(device)
                ref_batch = ref_batch.to(device)
                key = torch.randint(0, 255, (key_size_bytes,), dtype=torch.uint8).cpu().numpy().tobytes()
                with torch.amp.autocast("cuda", enabled=(args.mixed_precision and device.type == "cuda")):
                    recon, _, _, _ = model(raw_batch, key)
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
            torch.save(model.state_dict(), save_path)
        else:
            patience += 1

        if args.scheduler == "plateau":
            scheduler.step(score)
        else:
            scheduler.step()

        history["train_loss"].append(avg_loss)
        history["val_loss"].append(val_loss)
        history["val_psnr"].append(val_psnr)
        history["val_ssim"].append(val_ssim)

        if attacker is not None:
            print(f"Epoch {epoch:03d} | Loss {avg_loss:.6f} | Val PSNR {val_psnr:.2f} | Val SSIM {val_ssim:.4f} | Attacker {avg_attacker:.6f}")
        else:
            print(f"Epoch {epoch:03d} | Loss {avg_loss:.6f} | Val PSNR {val_psnr:.2f} | Val SSIM {val_ssim:.4f}")

        if patience >= args.early_stop_patience:
            print(f"Early stopping at epoch {epoch}. Best epoch {best_epoch} with score {best_score:.3f}")
            break

    log_path.write_text(json.dumps({"history": history, "best_epoch": best_epoch, "best_score": best_score}, indent=2))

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
        plt.savefig(plot_path)
        plt.close()
    except Exception as exc:
        print(f"Plotting failed: {exc}")

    print(f"Saved best checkpoint to {save_path}")


if __name__ == "__main__":
    main()
