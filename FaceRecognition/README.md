# Face recognition

| Stage | Task | Training launchers |
| --- | --- | --- |
| [Learn](learn/) | Recognize IDs 0–4 and train the rank-4 adapter using measured conductances. | [Baseline](learn/train_baseline.sh) · [Adapter](learn/train_adapter.sh) |
| [Unlearn](unlearn/) | Suppress ID 2 and evaluate the remaining identities. | [Baseline](unlearn/train_baseline.sh) · [Adapter](unlearn/train_adapter.sh) |
| [Continual Learn](continual_learn/) | Introduce ID 5 and evaluate whether ID 2 stays suppressed. | [Baseline](continual_learn/train_baseline.sh) · [Adapter](continual_learn/train_adapter.sh) |

## Evaluate accuracy

From the repository root, use Python 3.10 and run:

```bash
cd FaceRecognition
python -m pip install -r common/requirements.txt
python -m common.evaluate_accuracy --phase learn --output outputs/learn.csv
python -m common.evaluate_accuracy --phase unlearn --output outputs/unlearn.csv
python -m common.evaluate_accuracy --phase continual_learn --output outputs/continual_learn.csv
```

Each command evaluates the baseline and adapter checkpoints on CPU and writes correct predictions, total validation views and accuracy per identity. The first run downloads Olivetti Faces unless it is already cached. Set `SCIKIT_LEARN_DATA` to use an existing cache. For each original photograph, the experiment creates 29 augmented views, then splits the pooled views 80/20 using identity-stratified sampling and seed 10. Each identity contributes 60 validation views. Views from the same photograph can occur in both splits.

## Retrain a stage

From `FaceRecognition`, run the linked launchers, for example `bash unlearn/train_adapter.sh`. The Unlearn adapter starts from the archived backbone. Before training Continual Learn, run the corresponding Unlearn launcher to create its input checkpoint. To evaluate newly trained weights for both models in a phase, train both variants and pass `--retrained-dir outputs` to the evaluation command. For a single model, use, for example, `python -m common.evaluate_accuracy --stage unlearn --retrained-dir outputs --output outputs/retrained_unlearn.csv`.

The baseline Unlearn and Continual Learn launchers also simulate 100 independent trials of conductance write noise with a standard deviation of 1 µS. The Learn adapter reads the [measured conductance tables](learn/conductances/). Shared model code and [stage checkpoints](common/saved_models/) are under `common/`.

The [Fig. 3g plotting script](common/reported_figure/plot_accuracy.py) uses the archived, rounded figure values. Running it with `python common/reported_figure/plot_accuracy.py` redraws the published comparison. The software evaluation above computes predictions from weights. The figure archive contains no per-sample hardware predictions.
