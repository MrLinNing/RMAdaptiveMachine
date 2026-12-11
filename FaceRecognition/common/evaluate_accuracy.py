"""Evaluate the six Figure 3g software checkpoints on Olivetti validation views."""
import argparse
import csv
from pathlib import Path

import torch

from common.lora_utils_multi import LoRALinear_Attention, get_updated_model
from common.model_mixer import ChannelMixingMLP, MLP_Mixer, OutputMLP
from common.evaluate_baseline_write_noise import set_seed, validation_data

ROOT = Path(__file__).resolve().parent
# The compensation trainer constructs the six-ID split before selecting Learn IDs.
SPLITS = {
    "learn_software": "unlearn", "learn_rram_lora": "continual",
    "baseline_unlearn": "unlearn", "unlearn": "unlearn",
    "baseline_continual": "continual", "continual": "continual",
}
HEAD = ["OutputMLP.out_mlp"]
LAST = ["MixerStack.1.1.mlp3", "MixerStack.1.1.mlp4"] + HEAD
BOTH = ["MixerStack.0.1.mlp3", "MixerStack.0.1.mlp4"] + LAST
ADAPTERS = {
    "learn_rram_lora": [("lora1", 4, HEAD)],
    "unlearn": [("lora1", 8, LAST)],
    "continual": [("lora1", 8, LAST), ("lora2", 8, BOTH)],
}


def load_model(stage, checkpoint):
    model = MLP_Mixer(n_layers=2, n_channel=20, n_hidden=32, n_output=6,
                      image_size=16, patch_size=4, n_image_channel=1)
    for name, rank, layers in ADAPTERS.get(stage, []):
        model = get_updated_model(model, target_modules=(ChannelMixingMLP, OutputMLP),
                                  rank=rank, alpha=4.0, mode="add", lora_name=name,
                                  device="cpu", target_layers=layers)
    for module in model.modules():
        if isinstance(module, LoRALinear_Attention):
            module.set_active_loras(list(module.lora_branches))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model_state_dict", state))
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--phase", choices=("learn", "unlearn", "continual_learn"))
    group.add_argument("--stage", choices=SPLITS, action="append",
                        help="Select one or more stages. Default: all six.")
    parser.add_argument("--retrained-dir", type=Path,
                        help="Read run_<stage>/model.pth under this directory.")
    parser.add_argument("--output", type=Path, default=Path("software_accuracy.csv"))
    args = parser.parse_args()
    rows = []
    inputs = {}
    phases = {
        "learn": ("learn_software", "learn_rram_lora"),
        "unlearn": ("baseline_unlearn", "unlearn"),
        "continual_learn": ("baseline_continual", "continual"),
    }
    for stage in args.stage or phases.get(args.phase, SPLITS):
        split = SPLITS[stage]
        if split not in inputs:
            set_seed(10)
            inputs[split] = validation_data(split, 10, "cpu")
        images, labels = inputs[split]
        checkpoint = ROOT / "saved_models" / f"{stage}.pth"
        if args.retrained_dir:
            checkpoint = args.retrained_dir / f"run_{stage}" / "model.pth"
        model = load_model(stage, checkpoint)
        with torch.inference_mode():
            predictions = model(images).argmax(dim=1)
        n_classes = 6 if stage.endswith("continual") else 5
        for face_id in range(n_classes):
            mask = labels == face_id
            total = int(mask.sum())
            correct = int((predictions[mask] == face_id).sum())
            rows.append((stage, face_id, correct, total, correct / total))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("stage", "face_id", "correct", "total", "accuracy"))
        writer.writerows(rows)
    print(f"Wrote {len(rows)} stage/identity results to {args.output}")


if __name__ == "__main__":
    main()
