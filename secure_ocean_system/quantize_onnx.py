import argparse
from pathlib import Path

try:
    from onnxruntime.quantization import QuantType, quantize_dynamic
except Exception:  # pragma: no cover
    QuantType = None
    quantize_dynamic = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize ONNX model (dynamic INT8)")
    parser.add_argument("--input", required=True, help="Path to ONNX model")
    parser.add_argument("--output", required=True, help="Path to quantized ONNX model")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if quantize_dynamic is None:
        raise ImportError("onnxruntime is required for quantization")

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    quantize_dynamic(
        model_input=str(input_path),
        model_output=str(output_path),
        weight_type=QuantType.QInt8,
    )

    print(f"Saved quantized model to {output_path}")


if __name__ == "__main__":
    main()
