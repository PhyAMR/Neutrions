# Neutrions workspaces

This repository keeps two separate workspaces:

- [`project_development/`](project_development/) contains the existing
  Neutrions code, tests, documentation, outputs, and development data.
- [`project_presentation/`](project_presentation/) is a clean starter workspace
  with raw-data access and an empty, isolated Python environment.

Activate the environments from the repository root:

```bash
source project_development/.venv/bin/activate
# or
source project_presentation/.venv/bin/activate
```

The development environment contains the existing Neutrions dependencies.
The presentation environment is intentionally clean and does not install
Neutrions or its packages.
