# Face recognition

| Stage | Task | Training launchers |
| --- | --- | --- |
| [Learn](learn/) | Recognize IDs 0–4 and train the rank-4 adapter using measured conductances. | [Baseline](learn/train_baseline.sh) · [Adapter](learn/train_adapter.sh) |
| [Unlearn](unlearn/) | Suppress ID 2 and evaluate the remaining identities. | [Baseline](unlearn/train_baseline.sh) · [Adapter](unlearn/train_adapter.sh) |
| [Continual Learn](continual_learn/) | Introduce ID 5 and evaluate whether ID 2 stays suppressed. | [Baseline](continual_learn/train_baseline.sh) · [Adapter](continual_learn/train_adapter.sh) |

## Evaluate saved checkpoints

From the repository root, use Python 3.10 and run:

```bash
cd FaceRecognition
python -m pip install -r common/requirements.txt
python -m common.evaluate_accuracy --phase learn --output outputs/learn.csv
python -m common.evaluate_accuracy --phase unlearn --output outputs/unlearn.csv
python -m common.evaluate_accuracy --phase continual_learn --output outputs/continual_learn.csv
```

Each command evaluates the saved baseline and adapter weights as loaded, with no additional conductance perturbation and writes correct predictions, total validation views and accuracy per identity. The first run downloads Olivetti Faces unless it is already cached. Set `SCIKIT_LEARN_DATA` to use an existing cache. For each original photograph, the experiment creates 29 augmented views, then splits the pooled views 80/20 using identity-stratified sampling and seed 10. Each identity contributes 60 validation views. Views from the same photograph can occur in both splits.

## Retrain a stage

From `FaceRecognition`, run the linked launchers, for example `bash unlearn/train_adapter.sh`. The Unlearn adapter starts from the archived backbone. Before training Continual Learn, run the corresponding Unlearn launcher to create its input checkpoint. To evaluate newly trained weights for both models in a phase, train both variants and pass `--retrained-dir outputs` to the evaluation command. For a single model, use, for example, `python -m common.evaluate_accuracy --stage unlearn --retrained-dir outputs --output outputs/retrained_unlearn.csv`.

The baseline Unlearn and Continual Learn launchers also simulate 100 independent trials of conductance write noise with a standard deviation of 1 µS. The Learn adapter reads the [measured conductance tables](learn/conductances/). Shared model code and [stage checkpoints](common/saved_models/) are under `common/`.

## Reproduce the Fig. 3g RM baseline

The `baseline.log` files record training and validation before the separate conductance-aware evaluation. The inputs and outputs below correspond to the RM baseline bars in Fig. 3g. The published labels truncate the accuracy fractions to two decimal places.

| Stage | Evaluation | Per-identity results |
| --- | --- | --- |
| Learn | Load the archived Learn backbone and substitute the `new weights` column from the ten processed conductance tables. The original preprocessing preserved entries with an absolute programming error of at most 1 µS and substituted weights derived from a Gaussian perturbation of the target conductance for entries above that threshold. | [Accuracy CSV](learn/logs/baseline_conductance_accuracy.csv) |
| Unlearn | Average accuracy over 100 realizations of Gaussian write noise with a standard deviation of 1 µS. | [Noise log](unlearn/logs/baseline_write_noise_1us.log) · [Accuracy CSV](unlearn/logs/write_noise_1us_accuracy.csv) |
| Continual Learn | Use the same write-noise protocol with the Continual Learn baseline checkpoint. | [Noise log](continual_learn/logs/baseline_write_noise_1us.log) · [Accuracy CSV](continual_learn/logs/write_noise_1us_accuracy.csv) |

Run the following from `FaceRecognition` to evaluate the bundled checkpoints:

```bash
python -m learn.evaluate_baseline
python -m common.evaluate_baseline_write_noise --stage unlearn --checkpoint common/saved_models/baseline_unlearn.pth --output_dir outputs/unlearn_noise --noise_std_us 1 --runs 100 --seed 10
python -m common.evaluate_baseline_write_noise --stage continual --checkpoint common/saved_models/baseline_continual.pth --output_dir outputs/continual_learn_noise --noise_std_us 1 --runs 100 --seed 10
```

The Learn evaluator uses the fixed replacement weights. The two write-noise commands reproduce the archived CSVs on CPU with the pinned dependencies. To select CPU on a CUDA host, prefix the commands with `CUDA_VISIBLE_DEVICES=""`. CUDA uses a different random stream. The [Fig. 3g plotting script](common/reported_figure/plot_accuracy.py) redraws all bars from the [archived figure values](common/reported_figure/accuracy_data.csv).

## Reproduce the Fig. 3g RM-DLoRA accuracy

Evaluate the saved adapters on CPU from `FaceRecognition`:

```bash
python -m common.evaluate_accuracy --stage learn_rram_lora --output outputs/learn_adapter_accuracy.csv
python -m common.evaluate_accuracy --stage unlearn --output outputs/unlearn_adapter_accuracy.csv
python -m common.evaluate_accuracy --stage continual --output outputs/continual_learn_adapter_accuracy.csv
```

| Stage | Checkpoint evaluation | Training log |
| --- | --- | --- |
| Learn | [Accuracy CSV](learn/logs/adapter_accuracy.csv) | [Original run](learn/logs/adapter.log) |
| Unlearn | [Accuracy CSV](unlearn/logs/adapter_accuracy.csv) | [Original run](unlearn/logs/adapter.log) · [Rerun](unlearn/logs/adapter_rerun.log) |
| Continual Learn | [Accuracy CSV](continual_learn/logs/adapter_accuracy.csv) | [Original run](continual_learn/logs/adapter.log) |

These CSVs record CPU inference with the saved weights, including the correct prediction count and total validation views per identity. The Learn checkpoint includes the conductance-derived backbone weights and the compensation adapter. The Continual Learn evaluator activates both the Unlearn and Continual Learn branches. The resulting accuracy fractions reproduce all 16 evaluated RM-DLoRA bar values in Fig. 3g after truncation to two decimal places.
