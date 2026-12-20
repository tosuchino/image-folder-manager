from collections.abc import Collection
from pathlib import Path
from typing import Self

from image_dataset_manager.common.constants import (
    CONFIG_FILENAME,
    DEFAULT_IMAGE_EXTENSIONS,
    MANIFESTS_DIRNAME,
    SOURCE_MANIFEST_FILENAME,
    TEST_MANIFEST_FILENAME,
    TRAIN_MANIFEST_FILENAME,
    VAL_MANIFEST_FILENAME,
)
from image_dataset_manager.core.query import (
    RoleSummary,
    build_role_manifest,
    build_role_summary,
    export_samples_to_csv,
)
from image_dataset_manager.core.scanner import scan_dataset_folder
from image_dataset_manager.core.splitter import split_source_manifest
from image_dataset_manager.core.validator import (
    DatasetValidationResult,
    validate_datasets,
)
from image_dataset_manager.schemas.base import DatasetRole
from image_dataset_manager.schemas.config import DatasetConfig, SplitConfig
from image_dataset_manager.schemas.role import RoleDatasetManifest
from image_dataset_manager.schemas.source import (
    SourceDatasetEntry,
    SourceDatasetManifest,
)

__all__ = ["DatasetManager"]


class DatasetManager:
    """Stateful orchestrator managing a dataset workspace directory."""

    def __init__(
        self,
        workspace_dir: Path | str = Path("."),
        *,
        image_extensions: Collection[str] | None = None,
        split_config: SplitConfig | None = None,
    ) -> None:
        """Initialize an in-memory DatasetManager bound to workspace_dir.

        Args:
            workspace_dir: Root directory of the dataset workspace.
            image_extensions: Optional allowed image file extensions; defaults to
                DEFAULT_IMAGE_EXTENSIONS.
            split_config: Optional default SplitConfig; defaults to SplitConfig().
        """
        self._workspace_dir = Path(workspace_dir).resolve()
        self._config = DatasetConfig(
            image_extensions=(
                set(image_extensions)
                if image_extensions is not None
                else set(DEFAULT_IMAGE_EXTENSIONS)
            ),
            default_split_config=split_config or SplitConfig(),
        )
        self._source = SourceDatasetManifest()
        self._roles: dict[DatasetRole, RoleDatasetManifest] = {
            role: RoleDatasetManifest(role=role) for role in DatasetRole
        }

    # -----------------------------------------------------------------------
    # Workspace Path Properties
    # -----------------------------------------------------------------------
    @property
    def workspace_dir(self) -> Path:
        """Resolved root path of the dataset workspace."""
        return self._workspace_dir

    @property
    def config_path(self) -> Path:
        """Resolved path to dataset_config.json."""
        return self.workspace_dir / CONFIG_FILENAME

    @property
    def manifests_dir(self) -> Path:
        """Resolved path to the dataset_manifests directory."""
        return self.workspace_dir / MANIFESTS_DIRNAME

    @property
    def source_path(self) -> Path:
        """Resolved path to dataset_manifests/source.json."""
        return self.manifests_dir / SOURCE_MANIFEST_FILENAME

    def get_role_path(self, role: DatasetRole) -> Path:
        """Return manifest file path for a specific DatasetRole.

        Args:
            role: Target DatasetRole (TRAIN, VAL, or TEST).

        Returns:
            Resolved Path to the corresponding role manifest JSON file.
        """
        match role:
            case DatasetRole.TRAIN:
                fname = TRAIN_MANIFEST_FILENAME
            case DatasetRole.VAL:
                fname = VAL_MANIFEST_FILENAME
            case DatasetRole.TEST:
                fname = TEST_MANIFEST_FILENAME
        return self.manifests_dir / fname

    # -----------------------------------------------------------------------
    # State Properties
    # -----------------------------------------------------------------------
    @property
    def config(self) -> DatasetConfig:
        """Current DatasetConfig instance."""
        return self._config

    @property
    def source_manifest(self) -> SourceDatasetManifest:
        """Current SourceDatasetManifest instance."""
        return self._source

    @property
    def role_manifests(self) -> dict[DatasetRole, RoleDatasetManifest]:
        """Shallow copy of the role-to-manifest mapping."""
        return dict(self._roles)

    @property
    def is_locked(self) -> bool:
        """Whether TRAIN and VAL manifests are currently frozen."""
        return self._config.is_locked

    def get_role_manifest(self, role: DatasetRole) -> RoleDatasetManifest:
        """Return the RoleDatasetManifest for a specific DatasetRole.

        Args:
            role: Target DatasetRole (TRAIN, VAL, or TEST).

        Returns:
            Corresponding RoleDatasetManifest instance.
        """
        return self._roles[role]

    # -----------------------------------------------------------------------
    # Lifecycle & Persistence
    # -----------------------------------------------------------------------
    @classmethod
    def initialize(
        cls,
        workspace_dir: Path | str = Path("."),
        *,
        image_extensions: Collection[str] | None = None,
        split_config: SplitConfig | None = None,
        overwrite: bool = False,
    ) -> Self:
        """Initialize a new workspace on disk with config and 4 empty manifests.

        Args:
            workspace_dir: Root directory of the dataset workspace.
            image_extensions: Optional allowed image file extensions.
            split_config: Optional initial default SplitConfig.
            overwrite: If False, raises FileExistsError when dataset_config.json exists.

        Returns:
            Initialized and persisted DatasetManager instance.

        Raises:
            FileExistsError: If dataset_config.json already exists and overwrite is False.
        """
        manager = cls(
            workspace_dir=workspace_dir,
            image_extensions=image_extensions,
            split_config=split_config,
        )
        if manager.config_path.exists() and not overwrite:
            raise FileExistsError(
                f"Dataset config already exists: {manager.config_path}. "
                "Pass overwrite=True to reinitialize."
            )
        manager.save()
        return manager

    @classmethod
    def load(cls, workspace_dir: Path | str = Path(".")) -> Self:
        """Load an existing workspace (config + 4 manifests) from disk.

        Args:
            workspace_dir: Root directory of the dataset workspace.

        Returns:
            Loaded DatasetManager instance.
        """
        manager = cls(workspace_dir=workspace_dir)
        manager._config = DatasetConfig.load(manager.config_path)
        manager._source = SourceDatasetManifest.load(manager.source_path)

        for role in DatasetRole:
            role_path = manager.get_role_path(role)
            if role_path.exists():
                manager._roles[role] = RoleDatasetManifest.load(role_path)
            else:
                manager._roles[role] = RoleDatasetManifest(
                    role=role,
                    labels=dict(manager._source.labels),
                )
        return manager

    def save(self, *, indent: int = 2) -> None:
        """Persist DatasetConfig and all 4 manifest files into workspace_dir.

        Args:
            indent: JSON indentation level.
        """
        self._config.save(path=self.config_path, indent=indent)
        self._source.save(path=self.source_path, indent=indent)
        for role, manifest in self._roles.items():
            manifest.save(path=self.get_role_path(role), indent=indent)

    # -----------------------------------------------------------------------
    # Public Predicate Methods (GUI / CLI Fail-Fast Friendly)
    # -----------------------------------------------------------------------
    def is_name_available(self, name: str, exclude_id: str | None = None) -> bool:
        """Return True if the given dataset alias name is unused (optionally excluding an ID)."""
        return not any(
            ds.name == name and ds.dataset_id != exclude_id
            for ds in self._source.datasets
        )

    def can_edit_roles(self, target_roles: Collection[DatasetRole]) -> bool:
        """Return True if datasets touching target_roles can be modified under the current lock state."""
        if not self._config.is_locked:
            return True
        return (
            DatasetRole.TRAIN not in target_roles
            and DatasetRole.VAL not in target_roles
        )

    # -----------------------------------------------------------------------
    # Internal Helpers & Lock Guards
    # -----------------------------------------------------------------------
    def _find_source_dataset(self, identifier: str) -> SourceDatasetEntry:
        """Find the dataset from the given dataset id or alias name."""
        entry = next(
            (
                ds
                for ds in self._source.datasets
                if ds.dataset_id == identifier or ds.name == identifier
            ),
            None,
        )
        if entry is None:
            raise KeyError(f"Target dataset not found: {identifier}")
        return entry

    def _sync_role_manifests(self) -> None:
        """Recompute role manifests from source_manifest while respecting lock state."""
        partitioned = split_source_manifest(self._source)

        for role in DatasetRole:
            if self._config.is_locked and role in (
                DatasetRole.TRAIN,
                DatasetRole.VAL,
            ):
                continue

            entries = partitioned.get(role) or []
            self._roles[role] = build_role_manifest(
                source_manifest=self._source,
                role=role,
                entries=entries,
            )

    def _assert_name_available(self, name: str, exclude_id: str | None = None) -> None:
        if not self.is_name_available(name, exclude_id=exclude_id):
            raise ValueError(f"Dataset name already registered: '{name}'")

    def _assert_roles_editable(self, target_roles: Collection[DatasetRole]) -> None:
        if not self.can_edit_roles(target_roles):
            raise RuntimeError(
                "Workspace is locked: modifications affecting TRAIN or VAL splits are forbidden. "
                "Only TEST-only datasets can be modified while locked."
            )

    # -----------------------------------------------------------------------
    # Lock & Configuration Management
    # -----------------------------------------------------------------------
    def lock(self) -> None:
        """Lock workspace to freeze image_extensions, default_split_config, TRAIN, and VAL splits."""
        self._config.is_locked = True

    def unlock(self) -> None:
        """Unlock workspace to allow modifying configuration, TRAIN, and VAL splits."""
        self._config.is_locked = False

    def set_image_extensions(self, image_extensions: Collection[str]) -> None:
        """Update allowed image file extensions on the workspace.

        Args:
            image_extensions: New collection of allowed image file extensions.

        Raises:
            RuntimeError: If the workspace is currently locked.
            ValueError: If image_extensions is empty after normalization.
        """
        if self._config.is_locked:
            raise RuntimeError("Workspace is locked: cannot modify image_extensions.")
        self._config.image_extensions = DatasetConfig.normalize_extensions(
            set(image_extensions)
        )

    def set_default_split_config(
        self,
        split_config: SplitConfig,
        *,
        reapply_to_existing: bool = False,
    ) -> None:
        """Update default_split_config on the workspace.

        Args:
            split_config: New default sampling and splitting configuration.
            reapply_to_existing: If True, overwrites split_config on all registered
                datasets and regenerates role manifests.

        Raises:
            RuntimeError: If the workspace is currently locked.
        """
        if self._config.is_locked:
            raise RuntimeError(
                "Workspace is locked: cannot modify default_split_config."
            )
        self._config.default_split_config = split_config
        if reapply_to_existing:
            for ds in self._source.datasets:
                ds.split_config = split_config.model_copy(deep=True)
            self._source.touch()
            self._sync_role_manifests()

    # -----------------------------------------------------------------------
    # Dataset CRUD & Synchronization
    # -----------------------------------------------------------------------
    def add_dataset(
        self,
        name: str,
        path: Path | str,
        roles: Collection[DatasetRole],
        *,
        split_config: SplitConfig | None = None,
    ) -> SourceDatasetEntry:
        """Scan an ImageFolder directory, register it in source, and update role manifests.

        Args:
            name: Unique user-friendly name for the dataset.
            path: Root directory path following ImageFolder layout (root/class/file.ext).
            roles: Target DatasetRole values assigned to this dataset.
            split_config: Optional dataset-specific SplitConfig; defaults to
                config.default_split_config.

        Returns:
            Newly created SourceDatasetEntry registered in source_manifest.

        Raises:
            RuntimeError: If locked and roles include TRAIN or VAL.
            ValueError: If name is duplicated or folder labels mismatch existing labels.
        """
        # Validate inputs
        resolved_path = Path(path).resolve()
        if not resolved_path.is_dir():
            raise FileNotFoundError(
                f"Given dataset path is not found or not directory: {resolved_path}"
            )

        role_set = set(roles)
        self._assert_roles_editable(role_set)
        self._assert_name_available(name)

        effective_split_cfg = (
            split_config or self._config.default_split_config
        ).model_copy(deep=True)

        # Scan images
        entry = SourceDatasetEntry(
            name=name,
            path=resolved_path,
            roles=role_set,
            split_config=effective_split_cfg,
        )

        existing_label_map = self._source.label_to_idx if self._source.labels else None
        scan_result = scan_dataset_folder(
            dataset_path=resolved_path,
            dataset_id=entry.dataset_id,
            extensions=self._config.image_extensions,
            label_to_idx=existing_label_map,
            strict_labels=True,
        )

        # Update the source
        if not self._source.labels:
            self._source.labels = dict(scan_result.labels)

        self._source.datasets.append(entry)
        self._source.images.extend(scan_result.entries)
        self._source.touch()

        self._sync_role_manifests()
        return entry

    def remove_dataset(self, identifier: str) -> None:
        """Remove a dataset and its entries from source and regenerate role manifests.

        Args:
            identifier: Target dataset_id or dataset name.

        Raises:
            KeyError: If no matching dataset is found.
            RuntimeError: If locked and the dataset participates in TRAIN or VAL.
        """
        # Assert if the dataset is removable
        target = self._find_source_dataset(identifier)
        self._assert_roles_editable(target.roles)

        # Remove the dataset from the source
        self._source.datasets = [
            ds for ds in self._source.datasets if ds.dataset_id != target.dataset_id
        ]
        self._source.images = [
            img for img in self._source.images if img.dataset_id != target.dataset_id
        ]
        if not self._source.datasets:
            self._source.labels = {}

        # Update the source
        self._source.touch()
        self._sync_role_manifests()

    def update_dataset(
        self,
        identifier: str,
        *,
        roles: Collection[DatasetRole] | None = None,
        split_config: SplitConfig | None = None,
    ) -> SourceDatasetEntry:
        """Update target roles and/or split_config of a registered dataset and resplit.

        Args:
            identifier: Target dataset_id or dataset name.
            roles: Optional replacement set of DatasetRole values.
            split_config: Optional replacement SplitConfig.

        Returns:
            Updated SourceDatasetEntry instance.

        Raises:
            KeyError: If no matching dataset is found.
            RuntimeError: If locked and either old or new roles include TRAIN or VAL.
        """
        target = self._find_source_dataset(identifier)
        new_roles = set(roles) if roles is not None else set(target.roles)

        self._assert_roles_editable(target.roles | new_roles)

        target.roles = new_roles
        if split_config is not None:
            target.split_config = split_config.model_copy(deep=True)

        self._source.touch()
        self._sync_role_manifests()
        return target

    def rescan_dataset(self, identifier: str) -> SourceDatasetEntry:
        """Rescan filesystem directory for an existing dataset and regenerate role manifests.

        Args:
            identifier: Target dataset_id or dataset name.

        Returns:
            Updated SourceDatasetEntry instance.

        Raises:
            KeyError: If no matching dataset is found.
            RuntimeError: If locked and the dataset participates in TRAIN or VAL.
        """
        target = self._find_source_dataset(identifier)
        self._assert_roles_editable(target.roles)

        other_datasets_exist = len(self._source.datasets) > 1
        existing_label_map = self._source.label_to_idx if other_datasets_exist else None

        scan_result = scan_dataset_folder(
            dataset_path=target.path,
            dataset_id=target.dataset_id,
            extensions=self._config.image_extensions,
            label_to_idx=existing_label_map,
            strict_labels=other_datasets_exist,
        )

        if not other_datasets_exist:
            self._source.labels = dict(scan_result.labels)

        other_images = [
            img for img in self._source.images if img.dataset_id != target.dataset_id
        ]
        self._source.images = other_images + scan_result.entries
        self._source.touch()

        self._sync_role_manifests()
        return target

    def rename_dataset(self, identifier: str, new_name: str) -> None:
        """Rename a registered dataset across source and all role manifests.

        Args:
            identifier: Target dataset_id or current dataset name.
            new_name: New unique dataset name.

        Raises:
            KeyError: If no matching dataset is found.
            ValueError: If new_name is already used by another dataset.
        """
        target = self._find_source_dataset(identifier)
        self._assert_name_available(new_name, exclude_id=target.dataset_id)

        target.name = new_name
        self._source.touch()

        for role_manifest in self._roles.values():
            for ds in role_manifest.datasets:
                if ds.dataset_id == target.dataset_id:
                    ds.name = new_name

    def relocate_dataset_path(self, identifier: str, new_path: Path | str) -> None:
        """Relocate dataset root directory path across source and all role manifests.

        Args:
            identifier: Target dataset_id or dataset name.
            new_path: New existing root directory path for the dataset.

        Raises:
            KeyError: If no matching dataset is found.
            NotADirectoryError: If new_path does not exist on disk.
        """
        target = self._find_source_dataset(identifier)
        self._source.relocate_dataset_path(target.dataset_id, new_path)
        self._source.touch()

        for role_manifest in self._roles.values():
            if target.dataset_id in role_manifest.dataset_map:
                role_manifest.relocate_dataset_path(target.dataset_id, new_path)

    def rebuild(self) -> None:
        """Regenerate role manifests from source_manifest (respecting lock state)."""
        self._sync_role_manifests()

    # -----------------------------------------------------------------------
    # Validation, Summary & Export
    # -----------------------------------------------------------------------
    def validate(
        self,
        *,
        role: DatasetRole | None = None,
        check_files: bool = False,
        max_missing_samples: int = 5,
    ) -> DatasetValidationResult:
        """Validate source manifest (default) or a specific role manifest on disk.

        Args:
            role: Specific DatasetRole to validate; if None, validates source_manifest.
            check_files: If True, checks existence of every referenced image file.
            max_missing_samples: Maximum number of missing file paths to record.

        Returns:
            DatasetValidationResult summarizing missing directories and files.
        """
        target_manifest = self._source if role is None else self._roles[role]
        return validate_datasets(
            manifest=target_manifest,
            check_files=check_files,
            max_missing_samples=max_missing_samples,
        )

    def summarize(self) -> dict[DatasetRole, RoleSummary]:
        """Build summary statistics for all role manifests.

        Returns:
            Dictionary mapping each DatasetRole to its RoleSummary.
        """
        return {role: build_role_summary(self._roles[role]) for role in DatasetRole}

    def export_csv(
        self,
        output_path: Path | str,
        *,
        roles: Collection[DatasetRole] | None = None,
    ) -> Path:
        """Export one or more role manifests to a single UTF-8 CSV file.

        Args:
            output_path: Destination CSV file path.
            roles: Subset of DatasetRole values to export; defaults to all roles.

        Returns:
            Resolved Path to the saved CSV file.
        """
        target_roles = (
            [r for r in DatasetRole if r in set(roles)]
            if roles is not None
            else list(DatasetRole)
        )
        target_manifests = [self._roles[r] for r in target_roles]
        return export_samples_to_csv(
            manifests=target_manifests,
            output_path=output_path,
        )
