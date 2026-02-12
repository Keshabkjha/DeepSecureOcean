import argparse
from pathlib import Path

import subprocess
import sys

from secure_ocean_system.config import TrainConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ablation suite")
    parser.add_argument("--checkpoint", required=False, default=None)
    parser.add_argument("--data-root", default="secure_ocean_system/data/processed")
    parser.add_argument("--device", default=TrainConfig.device)
    parser.add_argument("--report-dir", default="reports")
    return parser.parse_args()


def run_case(name: str, args: argparse.Namespace, extra: list[str]) -> None:
    report_path = Path(args.report_dir) / f"{name}.json"
    project_root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        "-m",
        "secure_ocean_system.evaluate_security_suite",
        "--data-root",
        args.data_root,
        "--device",
        args.device,
        "--report-json",
        str(report_path),
    ]
    if args.checkpoint:
        cmd.extend(["--checkpoint", args.checkpoint])
    cmd.extend(extra)
    subprocess.run(cmd, check=True, cwd=project_root)


def main() -> None:
    args = parse_args()
    Path(args.report_dir).mkdir(parents=True, exist_ok=True)

    run_case("baseline", args, [])
    run_case("attack", args, ["--attack-noise-std", "0.02", "--attack-dropout", "0.1"]) 
    run_case("wrong_key", args, ["--wrong-key"]) 
    run_case("attack_wrong_key", args, ["--wrong-key", "--attack-noise-std", "0.02", "--attack-dropout", "0.1"]) 


if __name__ == "__main__":
    main()
