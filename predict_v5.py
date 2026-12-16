"""Replay Rishi Ajith's selected V5 with the original prompt and decode settings."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "starterkit"))
from baseline import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--data", type=Path, help="Override the split CSV path")
    parser.add_argument(
        "--adapter", type=Path, default=ROOT / "final_adapter_v5",
        help="Adapter directory, or a retrained checkpoint to evaluate",
    )
    parser.add_argument("--output", type=Path, help="Replay CSV path")
    args = parser.parse_args()
    data = args.data or ROOT / "data" / f"{args.split}.csv"
    if not data.is_file():
        parser.error(f"Missing {data}. Download the official split or pass --data.")
    output = args.output or ROOT / "runs" / f"v5_{args.split}_replay.csv"
    if output.resolve() == ROOT / "submission_v5.csv":
        parser.error("Choose a different output path from the selected submission.")

    predict(argparse.Namespace(
        data=data, adapter=args.adapter, output=output, batch=48, limit=0,
        max_new_tokens=128, prompt="schoolbook_digits",
    ))


if __name__ == "__main__":
    main()
