# Reproduce the conditional diffusion experiment

This workflow covers the generated images in Fig. 5d and the LPIPS comparison in Fig. 5e. It uses a class-conditioned DiT-B/2 with a ConvNeXt component, 128 × 128 RGB outputs, a 16 × 16 four-channel latent, and rank-4 LoRA with alpha 8. The archived images and metric tables are under [figure5/](figure5/).

| Stage | Training and conditioning | Figure inputs |
| --- | --- | --- |
| Learn | Train the backbone on Abstractionism, Cartoon, Dadaism and Expressionism. Freeze the backbone and train the Learn adapter on a fixed 0.5 µS Gaussian programming-noise realization. | [Samples and LPIPS](figure5/learn/) |
| Unlearn | Suppress Abstractionism and Cartoon while retaining Dadaism and Expressionism. Initialize from the pretrained DiT backbone. Keep the conditioning labels and replace the denoising targets for the two suppressed styles with independently sampled uniform values on `[0, 1)`. Retained styles keep the Gaussian noise targets. The archived rank-4 adapter was saved at step 300,000. | [Samples and LPIPS](figure5/unlearn/) |
| Continual Learn | Preserve the Unlearn correction by merging its scaled update into the frozen software backbone. Train a new rank-4 adapter on Dadaism and Expressionism plus the new styles Impressionism and Monet, using a 3:1 retained-to-new sampling ratio. The archived new adapter was saved at step 1,100,000. | [Samples and LPIPS](figure5/continual_learn/) |

With each style, the class order is Cats, Dogs, Rabbits. The style order is Abstractionism, Cartoon, Dadaism, Expressionism, Impressionism, Monet. This gives class IDs 0–17. The model reserves 30 conditioning embeddings plus the unconditional entry, which has ID 30.

## Setup

Use Python 3.10. Run the following from `ImageGeneration/` for CPU evaluation. For CUDA training or sampling, install the matching PyTorch and torchvision builds from the CUDA index for your driver instead of the CPU index below.

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Download the original style folders from [UnlearnCanvas](https://github.com/OPTML-Group/UnlearnCanvas#2-unlearncanvas-dataset). Point the command at the extracted directory containing `Abstractionism/Cats/1.jpg`:

```bash
python prepare_figure5_data.py /path/to/extracted/UnlearnCanvas
```

This verifies all 360 image hashes from the [exact sample list](figure5/samples.csv) and creates the six-style, three-animal subset under `dataset/canvas10`. The list supplies the class IDs and the 20 reference images per class. The training code center-crops to 128 × 128 and normalizes RGB values to `[-1, 1]`. Learn compensation uses the [archived 10/10 per-class train/evaluation split](figure5/learn_split.json) constructed with seed 123.

## Recompute Fig. 5e or redraw the archived figures

```bash
OMP_NUM_THREADS=4 python evaluate_figure5.py
python plot_figure5_samples.py
python plot_combined_lpips.py
```

The evaluator computes AlexNet LPIPS v0.1 between each generated PNG and the 20 references in its style–animal class. It selects the minimum distance, then averages the three class scores per style. It writes class-level and style-level CSVs and the recomputed plot to `outputs/lpips/`. On the archived inputs, all 36 bar values match to two decimal places. The plotting commands regenerate Fig. 5d and Fig. 5e from the archived samples and tables and can run without dataset or model weights. The historical full-parameter baseline snapshots at Unlearn step 30,000 and Continual Learn step 100,000 are unavailable in the archive. Their generated PNGs are included and are used for the metric recomputation.

## Generate Fig. 5d samples from checkpoints

The [weights directory](weights/) includes the three trained adapters. The original experiment archive supplies the two full-size model files outside this checkout. The training pipeline below can also produce new backbone and adapter checkpoints. The [checkpoint manifest](weights/manifest.json) identifies the original paths, sizes and SHA-256 hashes for the archived runs. For the archived run, use the original files corresponding to `dit_backbone.pt` and `learn_noisy_backbone.pt`:

```bash
python sample_figure5.py --device cuda:0 \
  --backbone /path/to/0230000.pt \
  --learn-noisy-backbone /path/to/noisy_base.pt
python plot_figure5_samples.py --samples outputs/samples_seed42
```

Sampling defaults to seed 42, 100 denoising steps, guidance scale 4, and six classes per batch. Each stage writes one PNG per class and a manifest. The VAE is loaded from the [pinned sd-vae-ft-ema revision](https://huggingface.co/stabilityai/sd-vae-ft-ema/tree/f04b2c4b98319346dad8c65879f680b1997b204a). Use `--seed 43 --output outputs/samples_seed43` to generate an independent sample grid. CUDA and CPU use different random streams. The archived PNGs provide the exact plotted images.

## Train all three stages

The launchers use a single CUDA device and write to `outputs/training/`. Choose a device with `CUDA_VISIBLE_DEVICES` and pass `UNLEARNCANVAS_ROOT` if the prepared dataset is elsewhere. The directory with the numerical prefix is assigned by the trainer. The paths below assume the first run for each stage.

```bash
bash train_figure5.sh backbone
export DIT_BACKBONE="$PWD/outputs/training/backbone/000-DiT-B-2/checkpoints/0230000.pt"
bash train_figure5.sh learn
bash train_figure5.sh unlearn
export UNLEARN_ADAPTER="$PWD/outputs/training/unlearn/000-DiT-B-2/checkpoints/0300000.pt"
bash train_figure5.sh continual_learn
```

Learn saves `noisy_base.pt` and `lora_best.pt` in `outputs/training/learn/`. To sample the new run, pass that noisy backbone and the three new adapters to `sample_figure5.py` with `--learn-adapter`, `--unlearn-adapter` and `--continual-learn-adapter` alongside the two backbone arguments.

The full-parameter training protocols are also available as `bash train_figure5.sh unlearn_full` and `bash train_figure5.sh continual_full`. The former saves the step-30,000 evaluation snapshot and continues to step 50,000. Set `UNLEARN_FULL_BACKBONE` to the latter checkpoint before starting the full-parameter Continual Learn run, which saves at step 100,000. Fresh training runs can differ from the archived runs.
