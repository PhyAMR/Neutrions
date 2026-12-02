# Neutrions

Neutrions is a reproducible inverse-beta-decay (IBD) pair-classification
pipeline for simulated detector events. The root-level
[`training.yaml`](training.yaml) configures processed-data paths, ordered model
features, chronological split ratios, HPO, calibration, threshold selection,
and output settings.

## Architecture

The installable `src`-layout package is `neutrions`:

- `neutrions.preprocessing` builds on-time and off-time pair Parquet tables
  from raw events.
- `neutrions.dataset`, `neutrions.features`, and `neutrions.splitting` provide
  shared pair-table loading, stateless feature augmentation, and leak-aware
  chronological splits.
- `neutrions.pipeline` orchestrates training, calibration, threshold
  selection, test evaluation, and artifact persistence.
- `neutrions.models` contains the model contract and implemented MLP;
  `neutrions.evaluation` contains calibration, metrics, and thresholds.
- `neutrions.diagnostics` contains the distribution audit, validation-only
  feature ablation, and cylinder visualization; `neutrions.visualization`
  contains reusable plotting utilities.
- `docs/` contains the model and evaluation references. `guides/` contains
  project workflow and historical scientific notes.
- Root `main.py` is a compatibility launcher for the training CLI. Use
  `neutrions-train` directly for normal operation.

Raw input belongs under `data/raw/`; processed Parquet files are written under
`data/processed/`. Run outputs are stored under `outputs/`.

## Install

Install the package into the project virtual environment in editable mode:

```bash
uv pip install --python .venv/bin/python --no-deps -e .
```

Editable installation makes the `neutrions` package and its console scripts
available from the repository and from other working directories.

## Commands

Run from the repository root:

```bash
.venv/bin/neutrions-preprocess --help
.venv/bin/neutrions-preprocess
.venv/bin/neutrions-preprocess --force

.venv/bin/neutrions-train --help
.venv/bin/neutrions-train --config training.yaml
.venv/bin/neutrions-train --config training.yaml --skip-hpo

.venv/bin/neutrions-audit --help
.venv/bin/neutrions-audit --sample 10000 \
  --output-dir outputs/diagnostics_sample

.venv/bin/neutrions-ablate --help
.venv/bin/neutrions-ablate \
  --model-params-json outputs/models/MLPModel/<run>/model/mlp_config.json
```

The equivalent module commands use the virtualenv interpreter:
`.venv/bin/python -m neutrions.preprocessing`,
`.venv/bin/python -m neutrions.pipeline`,
`.venv/bin/python -m neutrions.diagnostics.distributions`, and
`.venv/bin/python -m neutrions.diagnostics.feature_ablation`.

## Scientific safeguards

The preprocessing script reads `data.block_duration_ns` from `training.yaml`.
Training preserves chronological time-block splitting, the full off-time
context boundary guard, and cross-split raw-event disjointness. Sanitized
off-time pairs (`false_ibd == 0`) augment training only. Feature normalization
is adapted on `X_tr`; calibration uses grouped out-of-fold scores for threshold
selection and persists the final calibrator. The test split is reserved for
final evaluation. Feature ablation evaluates only the on-time validation
split and does not materialize or score test features.

The distribution audit and ablation use already processed files; neither
reprocesses raw data. Both leave `training.yaml` unchanged.

See [docs/MODELS.md](docs/MODELS.md),
[docs/EVALUATION.md](docs/EVALUATION.md), and
[guides/STRUCTURE_GUIDE.md](guides/STRUCTURE_GUIDE.md) for details.
