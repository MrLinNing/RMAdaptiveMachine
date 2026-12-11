# Face Recognition Task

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
