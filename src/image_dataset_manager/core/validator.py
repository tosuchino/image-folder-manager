from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field

from image_dataset_manager.schemas.role import RoleDatasetManifest
from image_dataset_manager.schemas.source import SourceDatasetManifest

__all__ = [
    "DatasetValidationResult",
    "validate_datasets",
]


class DatasetValidationResult(BaseModel):
    """Result of verifying dataset directories and image file existence on disk."""

    is_valid: Annotated[
        bool,
        Field(description="True if all checked directories and files exist on disk."),
    ]
    missing_datasets: Annotated[
        dict[str, Path],
        Field(
            description="Mapping of missing dataset ids to its configured target path."
        ),
    ] = Field(default_factory=dict)
    missing_images_count: Annotated[
        int,
        Field(description="Total count of referenced image files not found on disk."),
    ] = Field(default=0)
    missing_sample_paths: Annotated[
        list[Path],
        Field(description="Sample subset of missing image paths for error diagnosis."),
    ] = Field(default_factory=list)


def validate_datasets(
    manifest: SourceDatasetManifest | RoleDatasetManifest,
    check_files: bool = False,
    max_missing_samples: int = 5,
) -> DatasetValidationResult:
    """Validate whether dataset root directories and image files exist on disk."""
    # validate dataset directories
    all_dataset_paths: dict[str, Path] = {
        ds.dataset_id: ds.path for ds in manifest.datasets
    }
    valid_dataset_paths: dict[str, Path] = {
        dataset_id: path
        for dataset_id, path in all_dataset_paths.items()
        if path.is_dir()
    }
    missing_datasets: dict[str, Path] = {
        ds.dataset_id: ds.path
        for ds in manifest.datasets
        if ds.dataset_id not in valid_dataset_paths
    }

    # validate image files if required
    missing_samples: list[Path] = []
    missing_count = 0

    if check_files:
        valid_ids = valid_dataset_paths.keys()
        for entry in manifest.images:
            parent = all_dataset_paths.get(entry.dataset_id)
            full_path = parent / entry.rel_path if parent is not None else None

            is_present = (
                entry.dataset_id in valid_ids
                and full_path is not None
                and full_path.is_file()
            )
            if not is_present:
                missing_count += 1
                if full_path is not None and len(missing_samples) < max_missing_samples:
                    missing_samples.append(full_path)

    is_valid = len(missing_datasets) == 0 and missing_count == 0

    return DatasetValidationResult(
        is_valid=is_valid,
        missing_datasets=missing_datasets,
        missing_images_count=missing_count,
        missing_sample_paths=missing_samples,
    )
