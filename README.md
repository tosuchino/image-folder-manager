# image-dataset-manager

`image-dataset-manager` is a stateful workspace manager for reproducible `ImageFolder` (`root/class_name/image.ext`) datasets. It manages scanning, role splitting (`train` / `val` / `test`), label consistency, and workspace locking through a single orchestrator class: `DatasetManager`.

## Features (v0.1.0)

- **Single Orchestrator API:** All workspace operations go through `DatasetManager`.
- **Reproducibility Lock (`is_locked`):** Calling `lock()` freezes `image_extensions`, `default_split_config`, and `TRAIN` / `VAL` manifests while still allowing `TEST`-only dataset updates.
- **Deterministic Extensions:** `DatasetConfig.image_extensions` normalizes extensions (trimmed, lowercase, leading dot) and serializes them sorted in JSON for clean Git diffs.
- **Strict Label Consistency:** Enforces consistent class labels across datasets within a workspace (`strict_labels=True`).
- **Fail-Fast Predicates:** Exposes `is_name_available()` and `can_edit_roles()` for GUI/caller pre-checks alongside internal exception guards.

## Workspace Layout

```text
<workspace_dir>/
├── dataset_config.json
└── dataset_manifests/
    ├── source.json
    ├── train.json
    ├── val.json
    └── test.json
```

## Requirements

- Python 3.11+
- uv

## Installation

```sh
uv add image-dataset-manager
```

For local development:

```sh
uv sync --group dev
```

## Quick start

```python
from image_dataset_manager import DatasetManager, DatasetRole, SplitConfig

# 1. Initialize a new workspace
manager = DatasetManager.initialize(
    workspace_dir="my_workspace",
    image_extensions={".png", ".jpg", ".bmp"},
    split_config=SplitConfig(usage_size=1.0, val_size=0.2, test_size=0.1, seed=42),
)

# 2. Register an ImageFolder dataset and persist changes
manager.add_dataset(
    name="dataset_a",
    path="data/dataset_a",
    roles={DatasetRole.TRAIN, DatasetRole.VAL},
)
manager.save()

# 3. Reload, lock before training, and safely add a TEST-only dataset
manager = DatasetManager.load("my_workspace")
manager.lock()
manager.add_dataset(
    name="dataset_test",
    path="data/dataset_test",
    roles={DatasetRole.TEST},
)
manager.save()

# 4. Validate, summarize, and export to CSV
result = manager.validate(check_files=True)
summaries = manager.summarize()
manager.export_csv("exports/all_samples.csv")
```

## Development

```sh
# Run tests
uv run pytest -v

# Lint & format
uv run ruff check .
uv run ruff format --check .

# Type check
uv run pyright

# Format pyproject.toml (optional)
uvx taplo fmt pyproject.toml

# Build wheel and sdist
uv build
```

## Planned (Future Versions)

- Optional `typer` CLI (`[cli]` extra) wrapping DatasetManager.
- Opt-in multi-dataset label merging (`allow_new_labels`).
- Dataset registration in `ImageList` format.
