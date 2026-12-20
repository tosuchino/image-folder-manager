import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast

from sklearn.model_selection import train_test_split

from image_dataset_manager.schemas.base import DatasetRole, ImageEntry
from image_dataset_manager.schemas.config import SplitConfig
from image_dataset_manager.schemas.source import (
    SourceDatasetEntry,
    SourceDatasetManifest,
)

__all__ = [
    "RoleImages",
    "merge_role_images",
    "split_dataset_entries",
    "split_source_manifest",
    "subsample_by_usage",
]


@dataclass(frozen=True, slots=True)
class RoleImages:
    """Partitioned image entries grouped by DatasetRole."""

    train: list[ImageEntry] | None = None
    val: list[ImageEntry] | None = None
    test: list[ImageEntry] | None = None

    def get(self, role: DatasetRole) -> list[ImageEntry] | None:
        """Return entries for the given DatasetRole."""
        match role:
            case DatasetRole.TRAIN:
                return self.train
            case DatasetRole.VAL:
                return self.val
            case DatasetRole.TEST:
                return self.test

    def as_dict(self) -> dict[DatasetRole, list[ImageEntry]]:
        """Return active (non-None) role entries as a dictionary."""
        result: dict[DatasetRole, list[ImageEntry]] = {}
        if self.train is not None:
            result[DatasetRole.TRAIN] = self.train
        if self.val is not None:
            result[DatasetRole.VAL] = self.val
        if self.test is not None:
            result[DatasetRole.TEST] = self.test
        return result


def _sort_entries(entries: Iterable[ImageEntry]) -> list[ImageEntry]:
    """Sort ImageEntry list deterministically by (label_id, dataset_id, rel_path)."""
    return sorted(entries, key=lambda e: (e.label_id, e.dataset_id, e.rel_path))


def _resolve_per_class_count(
    per_class_count: int,
    labels: list[int],
    *,
    allow_equal_min: bool = True,
) -> int:
    """Validate per-class integer count against the smallest class and return total count."""
    if per_class_count < 1:
        raise ValueError(f"Per-class count must be >= 1, got {per_class_count}.")

    class_counts = Counter(labels)
    min_class_id, min_count = min(class_counts.items(), key=lambda x: x[1])

    if allow_equal_min:
        if per_class_count > min_count:
            raise ValueError(
                f"Requested per-class count ({per_class_count}) exceeds available samples "
                f"in class {min_class_id} ({min_count})."
            )
    else:
        if per_class_count >= min_count:
            raise ValueError(
                f"Requested per-class holdout count ({per_class_count}) must be less than "
                f"the smallest class {min_class_id} count ({min_count}) so samples remain."
            )

    return per_class_count * len(class_counts)


def _validate_single_dataset_entries(
    entries: list[ImageEntry],
    expected_dataset_id: str | None = None,
) -> str:
    """Ensure entries belong to a single unique dataset_id (and match expected_dataset_id if given)."""
    if not entries:
        raise ValueError("Cannot validate an empty list of ImageEntry.")

    dataset_ids = {e.dataset_id for e in entries}
    if len(dataset_ids) > 1:
        raise ValueError(
            f"Expected entries from a single dataset_id, got multiple: {sorted(dataset_ids)}."
        )

    actual_id = next(iter(dataset_ids))
    if expected_dataset_id is not None and actual_id != expected_dataset_id:
        raise ValueError(
            f"Dataset ID mismatch: expected {expected_dataset_id!r}, got {actual_id!r}."
        )
    return actual_id


def merge_role_images(items: Iterable[RoleImages]) -> RoleImages:
    """Merge multiple RoleImages instances into a single deterministically sorted RoleImages."""
    train_entries: list[ImageEntry] = []
    val_entries: list[ImageEntry] = []
    test_entries: list[ImageEntry] = []
    has_train = has_val = has_test = False

    for item in items:
        if item.train is not None:
            has_train = True
            train_entries.extend(item.train)
        if item.val is not None:
            has_val = True
            val_entries.extend(item.val)
        if item.test is not None:
            has_test = True
            test_entries.extend(item.test)

    return RoleImages(
        train=_sort_entries(train_entries) if has_train else None,
        val=_sort_entries(val_entries) if has_val else None,
        test=_sort_entries(test_entries) if has_test else None,
    )


def subsample_by_usage(
    entries: list[ImageEntry],
    usage_size: float,
    seed: int = 42,
) -> list[ImageEntry]:
    """Subsample ImageEntry records while preserving stratified class ratios.

    Args:
        entries: Source list of ImageEntry items.
        usage_size: Stratified fraction in (0.0, 1.0] if float,
            or fixed sample count per class if int (>= 1).
        seed: Random seed for deterministic subsampling.

    Returns:
        Deterministically sorted list of retained ImageEntry instances.
    """
    # Ensure entries are non-empty and belong to a single dataset
    total_count = len(entries)
    if total_count == 0:
        raise ValueError("Cannot subsample an empty list of ImageEntry.")

    _validate_single_dataset_entries(entries)

    labels = [e.label_id for e in entries]

    if isinstance(usage_size, int) and not isinstance(usage_size, bool):
        # Fixed per-class count sampling
        target_size: float | int = _resolve_per_class_count(
            per_class_count=usage_size,
            labels=labels,
            allow_equal_min=True,
        )
        if target_size == total_count:
            return _sort_entries(entries)
    else:
        # Stratified fractional sampling
        if isinstance(usage_size, bool) or not (0.0 < usage_size <= 1.0):
            raise ValueError(
                f"Float usage_size must be in (0.0, 1.0], got {usage_size}."
            )
        if math.isclose(usage_size, 1.0):
            return _sort_entries(entries)
        target_size = usage_size

    subsampled, _ = train_test_split(
        entries,
        train_size=target_size,
        stratify=labels,
        random_state=seed,
        shuffle=True,
    )
    return _sort_entries(subsampled)


def _extract_holdout(
    pool: list[ImageEntry],
    holdout_size: float,
    seed: int,
    reference_total: int | None = None,
) -> tuple[list[ImageEntry], list[ImageEntry]]:
    """Carve out a stratified holdout split from pool, returning (remaining, holdout)."""
    # Ensure pool is non-empty and belongs to a single dataset
    if not pool:
        raise ValueError("Cannot extract holdout from an empty pool.")
    _validate_single_dataset_entries(pool)

    # Holdout
    pool_count = len(pool)
    labels = [e.label_id for e in pool]

    if isinstance(holdout_size, int) and not isinstance(holdout_size, bool):
        effective_size: float | int = _resolve_per_class_count(
            per_class_count=holdout_size,
            labels=labels,
            allow_equal_min=False,
        )
    else:
        if isinstance(holdout_size, bool) or not (0.0 < holdout_size < 1.0):
            raise ValueError(
                f"Float holdout_size must be in (0.0, 1.0), got {holdout_size}."
            )
        # Adjust ratio if carving from a secondary pool relative to original total
        effective_size = (
            holdout_size * (reference_total / pool_count)
            if reference_total is not None and pool_count > 0
            else holdout_size
        )
        if effective_size >= 1.0:
            raise ValueError(
                f"Effective split ratio ({effective_size:.3f}) must be < 1.0."
            )

    remaining, holdout = cast(
        "tuple[list[ImageEntry], list[ImageEntry]]",
        train_test_split(
            pool,
            test_size=effective_size,
            stratify=labels,
            random_state=seed,
            shuffle=True,
        ),
    )
    return remaining, holdout


def _partition_pool(
    pool: list[ImageEntry],
    roles: set[DatasetRole],
    cfg: SplitConfig,
) -> RoleImages:
    """Partition an already-subsampled pool across requested roles."""
    original_total = len(pool)
    remaining = pool
    train_entries: list[ImageEntry] | None = None
    val_entries: list[ImageEntry] | None = None
    test_entries: list[ImageEntry] | None = None

    # 1. TEST: carve out if other roles remain, otherwise take entire pool
    if DatasetRole.TEST in roles:
        if roles - {DatasetRole.TEST}:
            remaining, test_raw = _extract_holdout(
                pool=remaining,
                holdout_size=cfg.test_size,
                seed=cfg.seed,
            )
            test_entries = _sort_entries(test_raw)
        else:
            test_entries = _sort_entries(remaining)
            remaining = []

    # 2. VAL: carve out if TRAIN remains, otherwise take entire remaining pool
    if DatasetRole.VAL in roles:
        if DatasetRole.TRAIN in roles:
            remaining, val_raw = _extract_holdout(
                pool=remaining,
                holdout_size=cfg.val_size,
                seed=cfg.seed,
                reference_total=original_total,
            )
            val_entries = _sort_entries(val_raw)
        else:
            val_entries = _sort_entries(remaining)
            remaining = []

    # 3. TRAIN: take whatever remains
    if DatasetRole.TRAIN in roles:
        train_entries = _sort_entries(remaining)

    return RoleImages(
        train=train_entries,
        val=val_entries,
        test=test_entries,
    )


def _split_single_pool(
    entries: list[ImageEntry],
    dataset_entry: SourceDatasetEntry,
) -> RoleImages:
    """Validate, subsample, and partition a single dataset's entries."""
    roles = dataset_entry.roles
    if not entries or not roles:
        return RoleImages()

    _validate_single_dataset_entries(
        entries, expected_dataset_id=dataset_entry.dataset_id
    )

    cfg = dataset_entry.split_config
    pool = subsample_by_usage(
        entries=entries,
        usage_size=cfg.usage_size,
        seed=cfg.seed,
    )
    return _partition_pool(pool=pool, roles=roles, cfg=cfg)


def split_dataset_entries(
    manifest: SourceDatasetManifest,
    dataset_id: str,
) -> RoleImages:
    """Extract and partition entries belonging to a single dataset_id in manifest.

    Supports all 8 combinations of {TRAIN, VAL, TEST}:
    - Empty set -> RoleImages() (unused)
    - Single role ({TRAIN}, {VAL}, or {TEST}) -> 100% of sampled pool
    - Multi-role combinations -> deterministic stratified holdout extraction
      (TEST carved first if present, then VAL if TRAIN is also present).
    """
    dataset_entry = manifest.dataset_map.get(dataset_id)
    if dataset_entry is None:
        raise KeyError(f"Dataset not found in manifest: {dataset_id}")

    if not dataset_entry.roles:
        return RoleImages()

    ds_images = manifest.get_images(dataset_id)
    if not ds_images:
        return RoleImages()

    return _split_single_pool(entries=ds_images, dataset_entry=dataset_entry)


def split_source_manifest(
    manifest: SourceDatasetManifest,
) -> RoleImages:
    """Partition all datasets in manifest in a single O(N) grouping pass."""
    dataset_ids = [e.dataset_id for e in manifest.datasets]
    aggregated: list[RoleImages] = [
        split_dataset_entries(manifest=manifest, dataset_id=ds_id)
        for ds_id in dataset_ids
    ]
    return merge_role_images(aggregated)
