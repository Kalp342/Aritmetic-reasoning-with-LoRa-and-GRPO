"""Verify the saved V5 generations and score them against the official CSVs."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "v5"
SELECTED_CSV_SHA256 = "71148c9846aa0acbcc3f5d21aa7d6c8a753401f8db83fe4236d1fe80dfadd731"
sys.path.insert(0, str(ROOT / "starterkit"))
from check_outputs import submission, validation


def adapter_parameters(path):
    # The safetensors header stores tensor shapes ahead of the tensor data.
    with path.open("rb") as file:
        header_length = int.from_bytes(file.read(8), "little")
        tensors = json.loads(file.read(header_length))
    tensors.pop("__metadata__", None)
    if not tensors or any(".lora_" not in name for name in tensors):
        raise ValueError("Expected an adapter containing only LoRA tensors")
    return sum(math.prod(tensor["shape"]) for tensor in tensors.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--replay", type=Path, help="Compare a new test CSV byte for byte")
    args = parser.parse_args()
    for split in ("validation", "test"):
        if not (args.data_dir / f"{split}.csv").is_file():
            parser.error(f"Missing {args.data_dir / f'{split}.csv'}")

    parameters = adapter_parameters(ROOT / "final_adapter_v5" / "adapter_model.safetensors")
    if parameters != 946_176:
        raise ValueError(f"Unexpected selected adapter size: {parameters:,} parameters")
    print(f"Trainable LoRA parameters: {parameters:,}")

    validation_data = args.data_dir / "validation.csv"
    validation_predictions = RESULTS / "validation_predictions.csv"
    submission(validation_data, validation_predictions, RESULTS / "validation.jsonl")
    scores = validation(validation_data, validation_predictions)
    for group in ("overall", "easy", "medium", "hard"):
        score = scores[group]
        print(f"Validation {group}: {score['correct']}/{score['n']} ({score['accuracy']:.2%})")

    selected = ROOT / "submission_v5.csv"
    result = submission(args.data_dir / "test.csv", selected, RESULTS / "test.jsonl")
    csv_bytes = selected.read_bytes()
    if result != {"rows": 600, "invalid": 0}:
        raise ValueError(f"Unexpected selected submission metadata: {result}")
    if hashlib.sha256(csv_bytes).hexdigest() != SELECTED_CSV_SHA256:
        raise ValueError("Selected CSV SHA-256 differs from the archived submission")
    print("Test: 600 distinct IDs in order, with answers matching saved completions")
    print(f"Selected CSV SHA-256: {SELECTED_CSV_SHA256}")
    if args.replay:
        if args.replay.read_bytes() != csv_bytes:
            raise ValueError(f"Replay differs byte for byte: {args.replay}")
        print("Replay CSV matches the selected submission byte for byte")


if __name__ == "__main__":
    main()
