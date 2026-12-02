# Project Structure and Commands

The project is installed as the `neutrions` package from `src/neutrions/`.
Training is orchestrated by `neutrions.pipeline`; root `main.py` forwards to
that CLI for compatibility and is not a separate workflow.

## Scientific workflow

1. **Raw events to pairs:** `neutrions.preprocessing` reads raw event/truth
   Parquet files and writes on-time and off-time pair features and labels.
2. **Load, split, and train:** `neutrions.dataset` and `neutrions.splitting`
   provide the shared I/O and chronological split plan used by
   `neutrions.pipeline`.
3. **Fit and evaluate:** `neutrions.models` contains the model contract and
   MLP; `neutrions.evaluation` contains calibration, metrics, and thresholds.
   The pipeline selects thresholds from grouped OOF-calibrated calibration
   scores, evaluates the held-out test set, and persists the established
   artifacts.
4. **Diagnostics:** `neutrions.diagnostics.distributions` audits existing
   processed files. `neutrions.diagnostics.feature_ablation` trains on
   chronological training rows and evaluates only validation rows. Neither
   processes raw data.
5. **Visualization:** `neutrions.visualization` provides reusable plotting
   functions; `neutrions.diagnostics.cylinder` is an import-safe standalone
   diagnostic.

## Configuration and reproducibility

[`training.yaml`](../training.yaml) is the active training/preprocessing
configuration. `neutrions.config` resolves relative paths from the repository
root. `neutrions.dataset` owns processed-pair schemas, projection, row
alignment, deterministic sampling, and derived-feature loading. The configured
feature list determines ordered model inputs.

Chronological time-block splitting, the full coincidence/off-time boundary
guard, event-ID disjointness, training-only off-time augmentation, and
deterministic seeding are scientific invariants. Feature normalization is
adapted on training data only; validation and test rows never contribute to
normalization.

## Install and run

From the repository root:

```bash
uv pip install --python .venv/bin/python --no-deps -e .
.venv/bin/neutrions-preprocess
.venv/bin/neutrions-train --config training.yaml
.venv/bin/neutrions-audit
.venv/bin/neutrions-ablate
```

Each command supports `--help`. Equivalent module entrypoints use
`.venv/bin/python -m` followed by `neutrions.preprocessing`,
`neutrions.pipeline`, `neutrions.diagnostics.distributions`, or
`neutrions.diagnostics.feature_ablation`.

The ablation runner requests only train and validation indices, and scores only
the on-time validation set. It never materializes a test feature matrix.
