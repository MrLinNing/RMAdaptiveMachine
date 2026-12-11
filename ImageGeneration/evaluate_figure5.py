"""Recompute Fig. 5e AlexNet LPIPS on the archived or regenerated PNGs."""
import argparse
import csv
from pathlib import Path

import lpips
import pandas as pd
from PIL import Image
import torch
from torchvision import transforms

from figure5 import CLASSES, ROOT, SERIES
from plot_combined_lpips import plot_combined
from train_cl import center_crop_arr


@torch.inference_mode()
def evaluate(args):
    with (ROOT / "samples.csv").open(newline="") as handle:
        records = list(csv.DictReader(handle))
    preprocess = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])

    def read(path):
        with Image.open(path) as im:
            return preprocess(center_crop_arr(im.convert("RGB"), 128))

    metric = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval().to(args.device)
    results = {stage: [] for stage in SERIES}
    for class_id, (style, animal) in enumerate(CLASSES):
        paths = [r["file"] for r in records if int(r["class_id"]) == class_id]
        references = torch.stack([read(args.data / name) for name in paths]).to(args.device)
        for stage, methods in SERIES.items():
            for method in methods:
                name = f"{method}_class_{class_id:02d}.png"
                sample = read(args.generated / stage / name).unsqueeze(0).to(args.device)
                distances = torch.cat([
                    metric(sample.expand_as(batch), batch).flatten()
                    for batch in references.split(16)
                ])
                if not torch.isfinite(distances).all():
                    raise ValueError(f"Nonfinite LPIPS for {stage}/{name}")
                nearest = distances.argmin().item()
                results[stage].append(dict(stage=method, class_id=class_id,
                                           style=style, animal=animal, lpips=distances[nearest].item(),
                                           generated_image=name, nearest_reference=paths[nearest],
                                           reference_count=len(paths)))
    directories = []
    for stage, rows in results.items():
        directory = args.output / stage
        directory.mkdir(exist_ok=True, parents=True)
        classes = pd.DataFrame(rows)
        styles = classes.groupby(["stage", "style"], sort=False).lpips.mean().reset_index()
        classes.to_csv(directory / "lpips_per_class.csv", index=False)
        styles.to_csv(directory / "lpips_per_style.csv", index=False)
        source = args.generated / stage / "sampling_manifest.json"
        (directory / source.name).write_text(source.read_text() if source.exists() else "{}\n")
        directories.append(directory)
        if args.generated.resolve() == ROOT.resolve():
            saved = pd.read_csv(ROOT / stage / "lpips_per_style.csv")
            comparison = styles.merge(saved, on=["stage", "style"], suffixes=("_new", "_archived"),
                                      validate="one_to_one")
            if len(comparison) != 12 or not comparison.lpips_new.round(2).equals(comparison.lpips_archived.round(2)):
                raise ValueError(f"{stage} LPIPS differs from the archived figure at two decimals")
            error = (comparison.lpips_new - comparison.lpips_archived).abs().max()
            print(f"{stage}: 12/12 bars match. Maximum absolute difference: {error:.8f}", flush=True)
    print(plot_combined(directories=directories, output_dir=args.output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dataset/canvas10"))
    parser.add_argument("--generated", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=Path("outputs/lpips"))
    parser.add_argument("--device", default="cpu")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
