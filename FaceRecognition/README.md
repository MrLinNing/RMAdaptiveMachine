# Face Recognition Task

## Compute Figure 3 per-identity accuracy

From the repository root, use Python 3.10 and run the following commands. The first evaluation downloads Olivetti Faces through scikit-learn unless the dataset is already cached. Set `SCIKIT_LEARN_DATA` to use an existing cache.

```bash
cd FaceRecognition/figure_3g/experiment
python -m pip install -r requirements.txt
python evaluate_accuracy.py --output software_accuracy.csv
```

The [evaluator](figure_3g/experiment/evaluate_accuracy.py) loads six stage checkpoints, predicts an identity for each validation input on CPU, and writes the correct count, sample count and accuracy for each enrolled identity. Learn uses IDs 0–4, Unlearn targets ID 2, and Continual Learn adds ID 5 while continuing to evaluate ID 2. Each identity contributes 60 validation views. To reproduce the training protocol, we generate 29 augmented views per original and perform a stratified 80/20 split of the resulting views with seed 10. Views of the same source photograph can therefore appear in both splits.

The software CSV evaluates the stored weights directly. The baseline Unlearn and Continual Learn launchers also run a separate 100-trial simulation with 1 µS write-noise standard deviation. The published Fig. 3g values are archived separately in [accuracy_data.csv](figure_3g/accuracy_data.csv). The figure archive contains rounded summaries and does not provide per-sample hardware predictions for an independent reconstruction of every plotted value.

### Train the Figure 3 models

Run these commands in the same experiment directory, in order. The launchers use the archived hyperparameters. Learn compensation reads the ten supplied measured conductance tables. Unlearn starts from the supplied backbone. Each Continual Learn launcher reads the corresponding newly trained Unlearn checkpoint.

```bash
bash run_learn_software.sh
bash run_learn_rram_lora.sh
bash run_unlearn.sh
bash run_continual.sh
bash run_baseline_unlearn.sh
bash run_baseline_continual.sh
python evaluate_accuracy.py --retrained-dir Fig_version_1 --output retrained_accuracy.csv
```

To evaluate a single stage, for example the adapter after forgetting ID 2, use `python evaluate_accuracy.py --stage unlearn`.

## System information

```
Python version: 3.10.16 (main, Dec 11 2024, 16:24:50) [GCC 11.2.0]
NumPy version: 1.26.4
PyTorch version: 2.7.1+cu126
CUDA version: 12.6
GPU device name: NVIDIA GeForce RTX 4090
```

## Initial Learn

```
bash run_learn.sh
```

## Machine Unlearn (baseline software)
```
bash run_baseline_unlearn.sh
```

## Machine Unlearn (our software)
```
bash run_unlearn.sh
```

## Continual Learn (baseline software)
```
bash run_baseline_continual.sh
```

## Continual Learn (our software)
```
bash run_continual.sh
```

## Reproduce Figure 3g

Figure 3g compares per-identity accuracy for RM and RM-DLoRA across Learn, Unlearn and Continual Learn. The [plotting script](figure_3g/plot_accuracy.py) reads the [reported accuracy values](figure_3g/accuracy_data.csv), rounded to two decimal places. ID 5 is introduced during Continual Learn and is plotted as zero in the two earlier panels.

From the repository root, run:

```bash
python -m pip install numpy==1.26.4 matplotlib==3.10.3
python FaceRecognition/figure_3g/plot_accuracy.py
```

The script writes `FaceRecognition/figure_3g/outputs/Figure_3g.pdf`. Use `--output DIRECTORY` to choose another output directory.
