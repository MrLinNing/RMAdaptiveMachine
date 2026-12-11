"""Sample the three Figure 5d RM-DLoRA stages with the archived DiT and VAE."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from diffusers.models import AutoencoderKL
from torchvision.utils import save_image

from diffusion import create_diffusion
from figure5 import CLASSES, SERIES, VAE_ID, VAE_REVISION
from models import DiT_models
from tools.lora import merge_lora_weights, update_model

WEIGHTS = Path(__file__).resolve().parent / "weights"


def checkpoint(path):
    with torch.serialization.safe_globals([argparse.Namespace]):
        return torch.load(path, map_location="cpu", weights_only=True)


def adapter(path):
    return {name.removeprefix("module."): value
            for name, value in checkpoint(path)["lora_params"].items()}


def load_stage(stage, args, device):
    base = args.learn_noisy_backbone if stage == "learn" else args.backbone
    model = DiT_models["DiT-B/2"](input_size=16, num_classes=30, in_channels=4,
                                  y_channels=4, convnext=True)
    model.load_state_dict(checkpoint(base)["model"])
    model.to(device)
    update_model(model, rank=4, alpha=8, device=str(device))
    paths = [base]
    if stage == "continual_learn":
        merge_lora_weights(model, adapter(args.unlearn_adapter), scaling=2)
        paths.append(args.unlearn_adapter)
    current = getattr(args, stage + "_adapter")
    trained = adapter(current)
    trainable = {key: value for key, value in model.named_parameters() if value.requires_grad}
    if trained.keys() != trainable.keys():
        raise ValueError(f"Adapter tensors do not match {stage}: {trained.keys() ^ trainable.keys()}")
    with torch.no_grad():
        for key, value in trained.items():
            if value.shape != trainable[key].shape:
                raise ValueError(f"Adapter tensor shape mismatch: {key}")
            trainable[key].copy_(value)
    return model.eval(), [str(p) for p in paths + [current]]


@torch.inference_mode()
def generate(args, stages):
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    vae = AutoencoderKL.from_pretrained(
        args.vae, revision=VAE_REVISION if args.vae == VAE_ID else None
    ).to(device).eval()
    diffusion = create_diffusion(str(args.steps))
    for stage in stages:
        target = args.output / stage
        target.mkdir(parents=True, exist_ok=False)
        model, files = load_stage(stage, args, device)
        torch.manual_seed(args.seed)
        labels = torch.arange(len(CLASSES), device=device)
        z = torch.randn(len(CLASSES), 4, 16, 16, device=device)
        selected = list(range(len(CLASSES))) if args.class_ids is None else args.class_ids
        for batch, y in zip(z[selected].split(6), labels[selected].split(6)):
            paired = torch.cat([batch, batch])
            denoised = diffusion.p_sample_loop(
                model.forward_with_cfg, paired.shape, noise=paired,
                clip_denoised=False, model_kwargs={"y": torch.cat([y, torch.full_like(y, 30)]),
                                                   "cfg_scale": 4.0},
                progress=False, device=device,
            )
            images = vae.decode(denoised[:len(batch)] / 0.18215).sample.cpu()
            for class_id, image in zip(y.tolist(), images):
                filename = f"{SERIES[stage][1]}_class_{class_id:02d}.png"
                save_image(image, target / filename, normalize=True, value_range=(-1, 1))
        metadata = dict(seed=args.seed, steps=args.steps, cfg_scale=4, batch_size=6,
                        device=args.device, class_ids=selected, checkpoints=files,
                        vae=args.vae, initial_noise_sha256=hashlib.sha256(
                            z.cpu().numpy().tobytes()).hexdigest())
        (target / "sampling_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"Completed {stage}: {target}", flush=True)
        del model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=SERIES, action="append", help="Default: all three stages")
    parser.add_argument("--backbone", type=Path, default=WEIGHTS / "dit_backbone.pt")
    parser.add_argument("--learn-noisy-backbone", type=Path, default=WEIGHTS / "learn_noisy_backbone.pt")
    for stage in SERIES:
        parser.add_argument("--" + stage.replace("_", "-") + "-adapter", type=Path,
                            default=WEIGHTS / f"{stage}_adapter.pt")
    parser.add_argument("--vae", default=VAE_ID)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("outputs/samples_seed42"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, choices=range(2, 1001), default=100,
                        metavar="[2–1000]")
    parser.add_argument("--class-ids", type=int, choices=range(18), nargs="+", metavar="[0–17]")
    args = parser.parse_args()
    stages = args.stage or list(SERIES)
    required = {getattr(args, stage + "_adapter") for stage in stages}
    if "learn" in stages:
        required.add(args.learn_noisy_backbone)
    if "unlearn" in stages or "continual_learn" in stages:
        required.add(args.backbone)
    if "continual_learn" in stages:
        required.add(args.unlearn_adapter)
    missing = sorted(str(path) for path in required if not path.is_file())
    if missing:
        parser.error("Missing checkpoints: " + ", ".join(missing))
    generate(args, stages)


if __name__ == "__main__":
    main()
