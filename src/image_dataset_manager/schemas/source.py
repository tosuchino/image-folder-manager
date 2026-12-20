from typing import Annotated

from pydantic import Field

from image_dataset_manager.common.utils import get_current_time
from image_dataset_manager.schemas.base import (
    BaseDatasetEntry,
    BaseDatasetManifest,
    DatasetRole,
)
from image_dataset_manager.schemas.config import SplitConfig

__all__ = [
    "SourceDatasetEntry",
    "SourceDatasetManifest",
]


class SourceDatasetEntry(BaseDatasetEntry):
    """Registered source dataset entry holding metadata and per-dataset split rules."""

    roles: Annotated[
        set[DatasetRole],
        Field(
            description="Target roles assigned to this dataset.",
        ),
    ] = Field(default_factory=set)
    split_config: Annotated[
        SplitConfig,
        Field(
            description="Concrete sampling and splitting parameters for this dataset."
        ),
    ] = Field(default_factory=SplitConfig)


class SourceDatasetManifest(BaseDatasetManifest[SourceDatasetEntry]):
    """Single Source of Truth manifest (source.json) holding all scanned dataset pools."""

    created_at: Annotated[
        str,
        Field(
            description="Timestamp when this source manifest was initialized.",
        ),
    ] = Field(default_factory=get_current_time)
    updated_at: Annotated[
        str,
        Field(
            description="Timestamp when this source manifest was last modified.",
        ),
    ] = Field(default_factory=get_current_time)

    def touch(self) -> None:
        """Update the updated_at timestamp to the current time."""
        self.updated_at = get_current_time()
