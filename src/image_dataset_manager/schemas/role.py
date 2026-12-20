from typing import Annotated

from pydantic import Field

from image_dataset_manager.schemas.base import (
    BaseDatasetEntry,
    BaseDatasetManifest,
    DatasetRole,
)

__all__ = [
    "RoleDatasetEntry",
    "RoleDatasetManifest",
]


class RoleDatasetEntry(BaseDatasetEntry):
    """Dataset reference entry included in a role-specific manifest."""


class RoleDatasetManifest(BaseDatasetManifest[RoleDatasetEntry]):
    """Derived manifest for a single active DatasetRole (train.json / val.json / test.json)."""

    role: Annotated[
        DatasetRole,
        Field(description="Target partition role represented by this manifest."),
    ]
