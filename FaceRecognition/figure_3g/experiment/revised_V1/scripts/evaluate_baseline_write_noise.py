import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from model_mixer import MLP_Mixer


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a baseline after RRAM write noise")
    parser.add_argument("--stage", choices=("unlearn", "continual"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--noise_std_us", type=float, default=1.0)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--gpu_id", type=int, default=3)
    return parser.parse_args()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def validation_data(stage, seed, device):
    transform = transforms.Compose([
        transforms.ToPILImage(), transforms.RandomRotation(30),
        transforms.RandomHorizontalFlip(),
        transforms.RandomResizedCrop(64, scale=(0.8, 1.2)),
        transforms.ToTensor(),
    ])
    images, labels = fetch_olivetti_faces(shuffle=True, return_X_y=True)
    selected_classes = list(range(5 if stage == "unlearn" else 6))
    mask = np.isin(labels, selected_classes)
    images = torch.tensor(images[mask].reshape(-1, 1, 64, 64), dtype=torch.float32)
    labels = torch.tensor(labels[mask], dtype=torch.long)

    augmented_images, augmented_labels = [], []
    for image, label in zip(images, labels):
        source = image.numpy().transpose((1, 2, 0))
        augmented_images.append(image.numpy())
        augmented_labels.append(label.item())
        for _ in range(29):
            augmented_images.append(transform(source).numpy())
            augmented_labels.append(label.item())

    augmented_images = torch.tensor(np.asarray(augmented_images), dtype=torch.float32)
    augmented_labels = torch.tensor(augmented_labels, dtype=torch.long)
    _, val_images, _, val_labels = train_test_split(
        augmented_images, augmented_labels, test_size=0.2,
        random_state=seed, stratify=augmented_labels.numpy())
    val_images = F.interpolate(
        val_images.reshape(-1, 1, 64, 64), size=(16, 16),
        mode="bilinear", align_corners=False)
    return val_images.to(device), val_labels.to(device)


def class_accuracy(model, images, labels):
    with torch.no_grad():
        predictions = model(images).argmax(dim=1)
    values = []
    for class_id in range(6):
        mask = labels == class_id
        values.append(float((predictions[mask] == class_id).float().mean()) if mask.any() else 0.0)
    return values


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = MLP_Mixer(n_layers=2, n_channel=20, n_hidden=32, n_output=6,
                      image_size=16, patch_size=4, n_image_channel=1).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    images, labels = validation_data(args.stage, args.seed, device)

    clean_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    conductance = {}
    scales = {}
    for name, parameter in model.named_parameters():
        if "weight" not in name:
            continue
        weight = parameter.detach()
        positive = max(0.0, float(weight.max()))
        negative = abs(min(0.0, float(weight.min())))
        scale = 30.0 / max(positive, negative) if max(positive, negative) > 0 else 1.0
        conductance[name] = 50.0 + scale * weight
        scales[name] = scale

    clean = class_accuracy(model, images, labels)
    trials = []
    generator = torch.Generator(device=device).manual_seed(args.seed + 1000)
    for run in range(args.runs):
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name not in conductance:
                    continue
                noise = torch.randn(parameter.shape, generator=generator, device=device)
                noisy_g = torch.clamp(conductance[name] + args.noise_std_us * noise, 20.0, 80.0)
                parameter.copy_((noisy_g - 50.0) / scales[name])
        trials.append(class_accuracy(model, images, labels))
        model.load_state_dict(clean_state)

    samples = np.asarray(trials)
    rows = []
    for class_id in range(6):
        rows.append({
            "class_id": class_id,
            "ideal_accuracy": clean[class_id],
            "noisy_mean": samples[:, class_id].mean(),
            "noisy_min": samples[:, class_id].min(),
            "noisy_max": samples[:, class_id].max(),
            "noisy_std": samples[:, class_id].std(),
        })
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "write_noise_1us_accuracy.csv", index=False)
    result = {
        "stage": args.stage, "checkpoint": str(Path(args.checkpoint).resolve()),
        "write_noise_std_us": args.noise_std_us, "monte_carlo_runs": args.runs,
        "conductance_range_us": [20.0, 80.0], "conductance_zero_us": 50.0,
        "classes": rows,
    }
    (output_dir / "write_noise_1us_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
