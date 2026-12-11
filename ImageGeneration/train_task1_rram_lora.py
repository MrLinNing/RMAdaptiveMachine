"""Task1: fixed RRAM backbone corruption, then task2-compatible LoRA recovery."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.utils import save_image
from diffusers.models import AutoencoderKL

from models import DiT_models
from diffusion import create_diffusion
from figure5 import VAE_ID, VAE_REVISION
from tools.lora import LoRALinear, update_model
from train_cl import CustomImageFolder, SubsetForLabels, center_crop_arr, setup_seed


@torch.no_grad()
def add_rram_noise(model, std, seed):
    """Perturb backbone matrix weights once, in conductance units [20, 80]."""
    if not math.isfinite(std) or std < 0:
        raise ValueError('noise std must be nonnegative')
    generator = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    records = []
    for name, module in model.named_modules():
        if not isinstance(module, (nn.Linear, nn.Conv2d)):
            continue
        weight = module.weight
        max_abs = weight.abs().max().item()
        scale = 30.0 / max_abs if max_abs else 1.0
        if std:
            noise = torch.randn(weight.shape, generator=generator, device=weight.device) * std
            restored = ((50 + scale * weight + noise).clamp(20, 80) - 50) / scale
            rms = (restored - weight).square().mean().sqrt().item()
            weight.copy_(restored)
        else:
            rms = 0.0
        records.append(dict(layer=name + '.weight', scale=scale, weight_noise_rms=rms))
    return records


def frozen_digest(model):
    digest = hashlib.sha256()
    for name, value in model.named_parameters():
        if not value.requires_grad:
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def evaluate(model, vae, diffusion, loader, device, seed):
    """Same images, VAE samples, timesteps and diffusion noise for every stage."""
    model.eval()
    sums = {}
    with torch.random.fork_rng(devices=[device.index]):
        setup_seed(seed)
        for images, labels in loader:
            labels = labels.to(device)
            latents = vae.encode(images.to(device)).latent_dist.sample() * 0.18215
            timesteps = torch.randint(0, diffusion.num_timesteps, (len(labels),), device=device)
            losses = diffusion.training_losses(model, latents, timesteps, model_kwargs={'y': labels})
            for label, loss, mse in zip(labels.tolist(), losses['loss'].tolist(), losses['mse'].tolist()):
                row = sums.setdefault(label, [0.0, 0.0, 0])
                row[0] += loss
                row[1] += mse
                row[2] += 1
    count = sum(row[2] for row in sums.values())
    return {'loss': sum(row[0] for row in sums.values()) / count,
            'mse': sum(row[1] for row in sums.values()) / count,
            'count': count,
            'per_class': {str(k): {'loss': v[0]/v[2], 'mse': v[1]/v[2], 'count': v[2]}
                          for k, v in sums.items()}}


@torch.no_grad()
def sample(model, vae, args, device, path):
    model.eval()
    diffusion = create_diffusion(str(args.sample_steps))
    with torch.random.fork_rng(devices=[device.index]):
        setup_seed(args.eval_seed)
        labels = torch.arange(12, device=device)
        z = torch.randn(12, 4, 16, 16, device=device)
        generated = []
        for start in range(0, 12, args.batch_size):
            batch = z[start:start + args.batch_size]
            y = labels[start:start + args.batch_size]
            samples = diffusion.p_sample_loop(
                model.forward_with_cfg, torch.cat([batch, batch]).shape,
                noise=torch.cat([batch, batch]), clip_denoised=False,
                model_kwargs={'y': torch.cat([y, torch.full_like(y, args.num_classes)]),
                              'cfg_scale': args.cfg_scale}, device=device, progress=False)
            generated.append(vae.decode(samples[:len(batch)] / 0.18215).sample.cpu())
        save_image(torch.cat(generated), path, nrow=3, normalize=True, value_range=(-1, 1))


def main(args):
    if not torch.cuda.is_available():
        raise RuntimeError('This experiment requires CUDA')
    if (args.steps < 0 or args.sample_steps < 0 or args.num_workers < 0
            or not math.isfinite(args.noise_std) or args.noise_std < 0
            or min(args.eval_per_class, args.batch_size, args.eval_every) < 1):
        raise ValueError('Invalid step, evaluation or batch size')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    setup_seed(args.seed)
    output = Path(args.results_dir)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'config.json').write_text(json.dumps(vars(args), indent=2))
    model = DiT_models['DiT-B/2'](input_size=16, num_classes=args.num_classes, convnext=True)
    checkpoint = torch.load(args.ckpt_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'])
    del checkpoint
    model.to(device)
    vae = AutoencoderKL.from_pretrained(
        args.vae_path, revision=VAE_REVISION if args.vae_path == VAE_ID else None
    ).to(device).eval()
    vae.requires_grad_(False)
    diffusion = create_diffusion('')
    transform = transforms.Compose([
        transforms.Lambda(lambda image: center_crop_arr(image.convert('RGB'), 128)),
        transforms.ToTensor(), transforms.Normalize([0.5]*3, [0.5]*3)])
    dataset = SubsetForLabels(CustomImageFolder(args.data_path, transform=transform,
                                               subfolders=['Cats', 'Dogs', 'Rabbits']), range(12))
    # Reserve stratified images from LoRA recovery; the original task1 model may have seen them.
    generator = torch.Generator().manual_seed(args.eval_seed)
    train_indices, eval_indices = [], []
    for label in range(12):
        indices = [i for i, (_, y) in enumerate(dataset.filtered_samples) if y == label]
        if len(indices) <= args.eval_per_class:
            raise ValueError(f'Class {label} needs more than {args.eval_per_class} images')
        indices = [indices[i] for i in torch.randperm(len(indices), generator=generator).tolist()]
        eval_indices.extend(indices[:args.eval_per_class])
        train_indices.extend(indices[args.eval_per_class:])
    split = {key: [dataset.filtered_samples[i][0] for i in indices]
             for key, indices in [('train', train_indices), ('eval', eval_indices)]}
    (output / 'split.json').write_text(json.dumps(split, indent=2))
    loader_kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
    train_loader = DataLoader(Subset(dataset, train_indices), shuffle=True, **loader_kwargs)
    eval_loader = DataLoader(Subset(dataset, eval_indices), shuffle=False, **loader_kwargs)
    metrics = {}

    def assess(stage):
        metrics[stage] = evaluate(model, vae, diffusion, eval_loader, device, args.eval_seed)
        print(stage, json.dumps(metrics[stage]), flush=True)
        (output / 'metrics.json').write_text(json.dumps(metrics, indent=2))
        if args.sample_steps:
            sample(model, vae, args, device, output / f'{stage}.png')

    assess('clean')
    records = add_rram_noise(model, args.noise_std, args.noise_seed)
    with (output / 'noise_layers.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    # Persist the actual noisy base, so adapters never need to regenerate its noise.
    torch.save({'model': {k: v.cpu() for k, v in model.state_dict().items()},
                'args': vars(args)}, output / 'noisy_base.pt')
    assess('noisy')
    update_model(model, rank=4, alpha=8, device=str(device))
    parameters = [p for p in model.parameters() if p.requires_grad]
    adapters = [name for name, module in model.named_modules() if isinstance(module, LoRALinear)]
    print(f'LoRA layers={len(adapters)}, trainable parameters={sum(p.numel() for p in parameters)}', flush=True)
    assert adapters and all(name.endswith(('A.weight', 'B.weight'))
                            for name, p in model.named_parameters() if p.requires_grad)
    before = frozen_digest(model)
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0)
    step = 0
    best = float('inf')

    def save_adapter(name):
        torch.save({'lora_params': {k: p.detach().cpu().clone() for k, p in model.named_parameters()
                                    if p.requires_grad}, 'rank': 4, 'alpha': 8,
                    'step': step, 'base_checkpoint': str((output / 'noisy_base.pt').resolve()),
                    'args': vars(args)}, output / name)

    while step < args.steps:
        model.train()
        for images, labels in train_loader:
            with torch.no_grad():
                latents = vae.encode(images.to(device)).latent_dist.sample() * 0.18215
            timesteps = torch.randint(0, diffusion.num_timesteps, (len(labels),), device=device)
            loss = diffusion.training_losses(model, latents, timesteps,
                                             model_kwargs={'y': labels.to(device)})['loss'].mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite training loss at step {step}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
            if step % 10 == 0:
                print(f'step={step} loss={loss.item():.6f}', flush=True)
            if step % args.eval_every == 0 or step == args.steps:
                score = evaluate(model, vae, diffusion, eval_loader, device, args.eval_seed)
                metrics[f'step_{step}'] = score
                print(f'eval step={step} loss={score["loss"]:.6f}', flush=True)
                (output / 'metrics.json').write_text(json.dumps(metrics, indent=2))
                save_adapter('lora_last.pt')
                if score['loss'] < best:
                    best = score['loss']
                    save_adapter('lora_best.pt')
                model.train()
            if step >= args.steps:
                break
    assert frozen_digest(model) == before, 'Frozen backbone changed during LoRA recovery'
    assess('recovered_last')
    if args.steps:
        saved = torch.load(output / 'lora_best.pt', map_location=device, weights_only=False)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in saved['lora_params']:
                    param.copy_(saved['lora_params'][name])
        assess('recovered_best')
    print(f'Done. Results: {output.resolve()}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt-path', default='model/task1/002-DiT-B-2/checkpoints/0230000.pt')
    parser.add_argument('--data-path', default='dataset/canvas10')
    parser.add_argument('--results-dir', default='model/task1_rram_lora')
    parser.add_argument('--vae-path', default=VAE_ID)
    parser.add_argument('--num-classes', type=int, default=30)
    parser.add_argument('--noise-std', type=float, default=5.0)
    parser.add_argument('--noise-seed', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--eval-seed', type=int, default=123)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--eval-every', type=int, default=200)
    parser.add_argument('--eval-per-class', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--lr', type=float, default=0.0002)
    parser.add_argument('--sample-steps', type=int, default=50, help='0 disables generation')
    parser.add_argument('--cfg-scale', type=float, default=4.0)
    main(parser.parse_args())
