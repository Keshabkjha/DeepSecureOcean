import argparse
from pathlib import Path
import subprocess
import sys

from secure_ocean_system.config import TrainConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-dataset evaluation runner")
    parser.add_argument("--data-roots", nargs="+", required=True, help="List of processed dataset roots")
    parser.add_argument("--checkpoint", required=False, default=None)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--device", default=TrainConfig.device)
    parser.add_argument("--report-dir", default="reports/cross_dataset")
    parser.add_argument("--wrong-key", action="store_true")

    parser.add_argument("--attack-noise-std", type=float, default=None)
    parser.add_argument("--attack-dropout", type=float, default=None)
    parser.add_argument("--attack-quant-levels", type=int, default=None)
    parser.add_argument("--attack-blur", type=int, default=None)
    parser.add_argument("--attack-bit-flip", type=float, default=None)
    parser.add_argument("--attack-block-drop", type=int, default=None)

    return parser.parse_args()


def add_optional(cmd: list[str], flag: str, value) -> None:
    if value is not None:
        cmd.extend([flag, str(value)])


def main() -> None:
    args = parse_args()
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    for root in args.data_roots:
        root_path = Path(root)
        name = root_path.name
        report_json = report_dir / f"{name}_security.json"
        report_csv = report_dir / f"{name}_security.csv"
        project_root = Path(__file__).resolve().parents[1]

        cmd = [
            sys.executable,
            "-m",
            "secure_ocean_system.evaluate_security_suite",
            "--data-root",
            str(root_path),
            "--split",
            args.split,
            "--device",
            args.device,
            "--report-json",
            str(report_json),
            "--report-csv",
            str(report_csv),
        ]

        if args.checkpoint:
            cmd.extend(["--checkpoint", args.checkpoint])
        if args.wrong_key:
            cmd.append("--wrong-key")

        add_optional(cmd, "--attack-noise-std", args.attack_noise_std)
        add_optional(cmd, "--attack-dropout", args.attack_dropout)
        add_optional(cmd, "--attack-quant-levels", args.attack_quant_levels)
        add_optional(cmd, "--attack-blur", args.attack_blur)
        add_optional(cmd, "--attack-bit-flip", args.attack_bit_flip)
        add_optional(cmd, "--attack-block-drop", args.attack_block_drop)

        subprocess.run(cmd, check=True, cwd=project_root)
        print(f"Finished {name} → {report_json}")


if __name__ == "__main__":
    main()
