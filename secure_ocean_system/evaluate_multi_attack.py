import argparse
from pathlib import Path
import subprocess
import sys

from secure_ocean_system.config import TrainConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-attack evaluation runner")
    parser.add_argument("--data-root", default="secure_ocean_system/data/processed")
    parser.add_argument("--checkpoint", required=False, default=None)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--device", default=TrainConfig.device)
    parser.add_argument("--report-dir", default="reports/multi_attack")
    parser.add_argument("--wrong-key", action="store_true")
    return parser.parse_args()


def run_case(name: str, args: argparse.Namespace, extra: list[str]) -> None:
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    report_json = report_dir / f"{name}.json"
    report_csv = report_dir / f"{name}.csv"

    cmd = [
        sys.executable,
        "-m",
        "secure_ocean_system.evaluate_security_suite",
        "--data-root",
        args.data_root,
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
    cmd.extend(extra)

    subprocess.run(cmd, check=True, cwd=Path(__file__).resolve().parents[1])


def main() -> None:
    args = parse_args()

    run_case("baseline", args, [])
    run_case("noise_heavy", args, ["--attack-noise-std", "0.05"]) 
    run_case("dropout_heavy", args, ["--attack-dropout", "0.2"]) 
    run_case("quant_low", args, ["--attack-quant-levels", "16"]) 
    run_case("blur_heavy", args, ["--attack-blur", "7"]) 
    run_case("bit_flip", args, ["--attack-bit-flip", "0.1"]) 
    run_case("block_drop", args, ["--attack-block-drop", "8"]) 


if __name__ == "__main__":
    main()
