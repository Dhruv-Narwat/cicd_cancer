# MLOps CI/CD Pipeline: Breast Cancer Classifier (Experiment Replica)

An experimental replica of [FuricBond/mlops-cicd](https://github.com/FuricBond/mlops-cicd).
The pipeline shape is the same (test, then simulated deploy, on GitHub Actions), but the
dataset, model and quality gates are different, and a few MLOps basics have been added.

## What changed from the original

| Area | Original | This replica |
|---|---|---|
| Dataset | Iris (150 rows, 4 features, 3 classes) | Breast Cancer Wisconsin (569 rows, 30 features, 2 classes) |
| Model | Logistic Regression | `StandardScaler` + `RandomForestClassifier` pipeline |
| Split | Random 80/20 | Stratified 80/20 |
| Metrics | Accuracy only | Accuracy, malignant precision/recall, macro F1 |
| Quality gates | accuracy >= 0.80 | accuracy >= 0.93 and malignant recall >= 0.90 |
| Config | Hardcoded | Centralised in `src/config.py` |
| Artifacts | None | `model.joblib` and `metrics.json` saved and uploaded by CI |
| CI jobs | test, deploy | lint, test, deploy (deploy downloads the artifacts) |
| Tests | 1 | 6 (gates, data shape, validity, reproducibility, artifact saving) |

## Structure

```
.github/workflows/ci-cd.yml   lint -> test -> deploy
src/config.py                 paths, hyperparameters, quality gate thresholds
src/data.py                   dataset loading and stratified split
src/model.py                  pipeline, training, metrics, persistence
tests/test_model.py           pytest suite
app.py                        entry point: train, save, sample prediction
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/model.py              # train and print metrics
python app.py                    # train, save artifacts, sample prediction
python -m pytest -v              # run the quality gates
```

Reference results (seed 42): accuracy about 0.956, malignant recall about 0.929.

## CI/CD flow

1. **lint**: flake8 on `src`, `tests`, `app.py`.
2. **test** (needs lint): installs dependencies, runs pytest, trains the model, uploads `artifacts/`.
3. **deploy** (needs test, push to `main` only): downloads the artifacts, prints the metrics and
   simulates deployment with `echo`. No real cloud target is configured.

## Experiments to try

- **Break the gate**: set `MIN_ACCURACY = 0.99` in `src/config.py`, push, and watch `test` fail
  and `deploy` get skipped. Revert to recover.
- **Swap the model**: edit `build_pipeline()` in `src/model.py` (for example `SVC` or
  `GradientBoostingClassifier`) and update `MODEL_PARAMS`.
- **Swap the dataset**: replace `load_breast_cancer` in `src/data.py` with `load_wine` or
  `load_digits`, then update the shape assertions in `test_data_shape`, the class names in the
  metrics, and the gates. Note that `pos_label=0` in `src/model.py` only applies to binary targets.
- **Pull request flow**: open a PR and confirm that lint and test run but deploy is skipped.
- **Add a matrix**: test on Python 3.10, 3.11 and 3.12 using `strategy.matrix`.
