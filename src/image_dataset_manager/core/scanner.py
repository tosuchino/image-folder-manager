import os
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field

from image_dataset_manager.common.constants import DEFAULT_IMAGE_EXTENSIONS
from image_dataset_manager.schemas.base import ImageEntry

__all__ = ["ScanResult", "scan_dataset_folder", "scan_labels"]


class ScanResult(BaseModel):
    """Result object summarizing an ImageFolder directory scan."""

    dataset_id: Annotated[
        str, Field(description="Assigned unique identifier for the scanned dataset.")
    ]
    root_path: Annotated[
        Path, Field(description="Scanned dataset root directory path.")
    ]
    entries: Annotated[
        list[ImageEntry], Field(description="Discovered valid ImageEntry instances.")
    ]
    labels: Annotated[
        dict[int, str],
        Field(description="Resolved canonical label mapping (label_id -> label_name)."),
    ]
    ignored_file_count: Annotated[
        int,
        Field(
            description="Count of skipped non-image or hidden files.",
        ),
    ] = Field(default=0)


def _get_class_directories(root: Path) -> list[Path]:
    """Validate root and return sorted immediate class subdirectories."""
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset root directory not found: {root}")

    with os.scandir(root) as it:
        class_folders = sorted(
            [Path(e.path) for e in it if e.is_dir() and not e.name.startswith(".")],
            key=lambda p: p.name,
        )

    if not class_folders:
        raise ValueError(
            f"No class subdirectories found in '{root}'. "
            "Expected ImageFolder structure: root/class_name/xxx.ext"
        )

    return class_folders


def _scan_class_folder(
    class_dir: Path,
    label: str,
    label_id: int,
    dataset_id: str,
    allowed_extensions: Collection[str],
) -> tuple[list[ImageEntry], int]:
    """Scan and construct valid ImageEntry items within a single class directory."""
    entries: list[ImageEntry] = []
    ignored_count = 0

    with os.scandir(class_dir) as it:
        file_entries = sorted([f for f in it if f.is_file()], key=lambda f: f.name)

    for f in file_entries:
        if f.name.startswith("."):
            ignored_count += 1
            continue

        _, ext = os.path.splitext(f.name)
        if ext.lower() not in allowed_extensions:
            ignored_count += 1
            continue

        entries.append(
            ImageEntry(
                dataset_id=dataset_id,
                rel_path=Path(label) / f.name,
                label_id=label_id,
            )
        )

    return entries, ignored_count


def scan_labels(dataset_path: Path | str) -> list[str]:
    """Scan and retrieve sorted class label names from an ImageFolder directory."""
    root = Path(dataset_path).resolve()
    class_folders = _get_class_directories(root)
    return [p.name for p in class_folders]


def scan_dataset_folder(
    dataset_path: Path | str,
    dataset_id: str,
    extensions: Collection[str] = DEFAULT_IMAGE_EXTENSIONS,
    label_to_idx: Mapping[str, int] | None = None,
    strict_labels: bool = True,
) -> ScanResult:
    """Scan an ImageFolder dataset and construct ImageEntry records with label_id.

    Args:
        dataset_path: Root path of the ImageFolder dataset.
        dataset_id: Immutable unique identifier to assign to each ImageEntry.
        extensions: Allowed file extensions (case-insensitive, leading dot optional).
        label_to_idx: Optional existing mapping of label_name -> label_id.
            - If provided and strict_labels=True: unknown folder names raise ValueError.
            - If provided and strict_labels=False: unknown folders get newly allocated IDs.
            - If None: allocates sequential IDs (0, 1, ...) from sorted folder names.
        strict_labels: Whether to reject class folders missing from label_to_idx.
    """
    root = Path(dataset_path).resolve()
    class_folders = _get_class_directories(root)

    norm_extensions = {
        ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in extensions
    }

    resolved_label_to_idx: dict[str, int] = (
        dict(label_to_idx) if label_to_idx is not None else {}
    )
    next_id = max(resolved_label_to_idx.values(), default=-1) + 1

    all_entries: list[ImageEntry] = []
    total_ignored = 0

    for folder in class_folders:
        label = folder.name

        if label in resolved_label_to_idx:
            label_id = resolved_label_to_idx[label]
        elif label_to_idx is not None and strict_labels:
            raise ValueError(
                f"Unexpected class label '{label}' found in '{root}'. "
                f"Expected labels: {sorted(label_to_idx.keys())}"
            )
        else:
            label_id = next_id
            resolved_label_to_idx[label] = label_id
            next_id += 1

        entries, ignored = _scan_class_folder(
            class_dir=folder,
            label=label,
            label_id=label_id,
            dataset_id=dataset_id,
            allowed_extensions=norm_extensions,
        )
        all_entries.extend(entries)
        total_ignored += ignored

    if not all_entries:
        raise ValueError(
            f"No valid image files discovered in '{root}' "
            f"matching extensions: {sorted(norm_extensions)}"
        )

    resolved_labels = {
        idx: name
        for name, idx in sorted(resolved_label_to_idx.items(), key=lambda x: x[1])
    }

    return ScanResult(
        dataset_id=dataset_id,
        root_path=root,
        entries=all_entries,
        labels=resolved_labels,
        ignored_file_count=total_ignored,
    )
