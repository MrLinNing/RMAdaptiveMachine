"""Evaluate the Fig. 3g Learn baseline with the archived replacement weights."""
import argparse
import csv
from pathlib import Path

import pandas as pd
import torch

from common.evaluate_baseline_write_noise import set_seed, validation_data
from common.evaluate_accuracy import load_model

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/learn_baseline_accuracy.csv"))
    args = parser.parse_args()

    set_seed(10)
    # The original notebook builds the six-ID split, then reports IDs 0–4.
    images, labels = validation_data("continual", seed=10, device="cpu")
    model = load_model("learn_software", ROOT / "common/checkpoint/model_mixer.pth")
    state = model.state_dict()
    for name, weights in model.named_parameters():
        if weights.ndim != 2:
            continue
        conductance_csv = ROOT / "learn/conductances" / f"processed_add_(final-results)-{name}.csv"
        replacement = pd.read_csv(conductance_csv)["new weights"].to_numpy()
        state[name] = torch.as_tensor(replacement, dtype=weights.dtype).reshape(weights.shape)
    model.load_state_dict(state)

    with torch.inference_mode():
        predictions = model(images).argmax(dim=1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("class_id", "correct", "total", "accuracy"))
        for class_id in range(5):
            mask = labels == class_id
            total = int(mask.sum())
            correct = int((predictions[mask] == class_id).sum())
            writer.writerow((class_id, correct, total, correct / total))
    print(f"Wrote Learn baseline accuracy to {args.output}")


if __name__ == "__main__":
    main()
