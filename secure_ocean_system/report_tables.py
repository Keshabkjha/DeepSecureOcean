import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate LaTeX tables from CSV reports")
    parser.add_argument("--csv", required=True, help="Path to CSV report")
    parser.add_argument("--output", default="reports/table.tex")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.csv)
    latex = df.to_latex(index=False, float_format="%.4f")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(latex)
    print(f"Saved LaTeX table to {out}")


if __name__ == "__main__":
    main()
