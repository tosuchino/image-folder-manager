import csv
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field

from image_dataset_manager.schemas.base import (
    DatasetRole,
    ImageEntry,
)
from image_dataset_manager.schemas.role import (
    RoleDatasetEntry,
    RoleDatasetManifest,
)
from image_dataset_manager.schemas.source import SourceDatasetManifest

__all__ = [
    "RoleSummary",
    "build_role_manifest",
    "build_role_summary",
    "count_by_dataset_id",
    "count_by_label_id",
    "export_samples_to_csv",
    "extract_dataset_ids",
    "extract_label_ids",
    "filter_by_dataset_id",
    "filter_by_label_id",
]


class RoleSummary(BaseModel):
    """Summary statistics of a RoleDatasetManifest."""

    role: Annotated[DatasetRole, Field(description="Target dataset role.")]
    total_samples: Annotated[int, Field(description="Total image count in this role.")]
    label_counts: Annotated[
        dict[str, int],
        Field(description="Sample counts keyed by canonical label name."),
    ]
    dataset_counts: Annotated[
        dict[str, int],
        Field(description="Sample counts keyed by dataset name."),
    ]


def extract_dataset_ids(entries: Iterable[ImageEntry]) -> set[str]:
    """Extract unique dataset_id values from ImageEntry records."""
    return {entry.dataset_id for entry in entries}


def extract_label_ids(entries: Iterable[ImageEntry]) -> set[int]:
    """Extract unique label_id values from ImageEntry records."""
    return {entry.label_id for entry in entries}


def count_by_label_id(entries: Iterable[ImageEntry]) -> dict[int, int]:
    """Count the occurrences of each class label_id across the entries."""
    return dict(Counter(entry.label_id for entry in entries))


def count_by_dataset_id(entries: Iterable[ImageEntry]) -> dict[str, int]:
    """Count the occurrences of each dataset_id across the entries."""
    return dict(Counter(entry.dataset_id for entry in entries))


def filter_by_dataset_id(
    entries: Iterable[ImageEntry],
    dataset_id: str,
) -> list[ImageEntry]:
    """Filter entries matching a specific dataset_id."""
    return [entry for entry in entries if entry.dataset_id == dataset_id]


def filter_by_label_id(
    entries: Iterable[ImageEntry],
    label_id: int,
) -> list[ImageEntry]:
    """Filter entries matching a specific class label_id."""
    return [entry for entry in entries if entry.label_id == label_id]


def build_role_manifest(
    source_manifest: SourceDatasetManifest,
    role: DatasetRole,
    entries: Iterable[ImageEntry],
) -> RoleDatasetManifest:
    """Construct a self-contained RoleDatasetManifest from SourceDatasetManifest and role entries."""
    entry_list = list(entries)
    used_dataset_ids = extract_dataset_ids(entry_list)

    role_datasets = [
        RoleDatasetEntry(
            dataset_id=ds.dataset_id,
            name=ds.name,
            path=ds.path,
        )
        for ds in source_manifest.datasets
        if ds.dataset_id in used_dataset_ids
    ]

    return RoleDatasetManifest(
        role=role,
        labels=dict(source_manifest.labels),
        datasets=role_datasets,
        images=entry_list,
    )


def build_role_summary(manifest: RoleDatasetManifest) -> RoleSummary:
    """Compute sample counts and per-class/per-dataset distributions for a RoleDatasetManifest."""
    raw_label_counts = count_by_label_id(manifest.images)
    raw_ds_counts = count_by_dataset_id(manifest.images)

    return RoleSummary(
        role=manifest.role,
        total_samples=len(manifest.images),
        label_counts={
            manifest.labels[idx]: raw_label_counts.get(idx, 0)
            for idx in sorted(manifest.labels.keys())
        },
        dataset_counts={
            ds.name: raw_ds_counts.get(ds.dataset_id, 0) for ds in manifest.datasets
        },
    )


def export_samples_to_csv(
    manifests: RoleDatasetManifest | Iterable[RoleDatasetManifest],
    output_path: Path | str,
) -> Path:
    """Export samples from one or more RoleDatasetManifest instances to a UTF-8 CSV file."""
    target_manifests = (
        [manifests] if isinstance(manifests, RoleDatasetManifest) else list(manifests)
    )
    dest = Path(output_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    header = ["role", "dataset_id", "dataset_name", "label_id", "label", "full_path"]

    with dest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for manifest in target_manifests:
            ds_map = manifest.dataset_map
            labels = manifest.labels
            for entry in manifest.images:
                dataset = ds_map.get(entry.dataset_id)
                if dataset is None:
                    raise KeyError(f"Referenced dataset not found: {entry.dataset_id}")
                if entry.label_id not in labels:
                    raise ValueError(
                        f"Label ID {entry.label_id} is not registered in manifest labels."
                    )
                writer.writerow(
                    [
                        manifest.role.value,
                        entry.dataset_id,
                        dataset.name,
                        entry.label_id,
                        labels[entry.label_id],
                        str(manifest.get_full_path(entry)),
                    ]
                )

    return dest
