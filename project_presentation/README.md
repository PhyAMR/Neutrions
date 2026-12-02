# Presentation workspace

This is a clean starter workspace, separate from the existing code in
[`project_development/`](../project_development/). Its Python environment has
no Neutrions package or legacy project dependencies installed.

Activate the environment from the repository root:

```bash
source project_presentation/.venv/bin/activate
```

Raw input data is available under `data/raw/`. The raw files are hard-linked
to `project_development/data/raw/` to avoid duplicating their disk usage;
modifying a linked file's contents affects both workspaces. Processed data and
outputs for new presentation work belong in `data/processed/` and `outputs/`.
