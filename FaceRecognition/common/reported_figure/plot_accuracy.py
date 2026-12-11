"""Plot Figure 3g from the reported per-identity face-recognition accuracies."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
STAGES = ["Learn", "Unlearn", "Continual Learn"]


def accuracy_panel(out):
    with (ROOT / "accuracy_data.csv").open(newline="") as handle:
        data = list(csv.DictReader(handle))
    fig, axes = plt.subplots(3, 1, figsize=(7, 5), sharex=True, layout="constrained")
    for stage, ax in zip(STAGES, axes):
        group = sorted((r for r in data if r["task"] == stage), key=lambda r: int(r["class_id"]))
        ids = np.array([int(r["class_id"]) for r in group])
        np.testing.assert_array_equal(ids, np.arange(6))
        for shift, key, label, color in [(-.18, "baseline", "RM (Baseline)", "#b49abe"),
                                          (.18, "our_lora", "RM-DLoRA", "#8fbac9")]:
            bars = ax.bar(ids + shift, [float(r[key]) for r in group], .36,
                          label=label, color=color)
            ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=1)
        ax.set(title=stage, ylim=(0, 1.22), ylabel="Accuracy", yticks=[0, .5, 1])
    axes[0].legend(loc="lower left", fontsize=8)
    axes[-1].set(xticks=ids, xticklabels=[f"ID {i}" for i in ids])
    fig.savefig(out / "Figure_3g.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    accuracy_panel(out)
