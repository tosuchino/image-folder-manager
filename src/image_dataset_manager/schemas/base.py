from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Generic, Self, TypeVar

from pydantic import (
    BaseModel,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
)

from image_dataset_manager.common.io import load_json, save_json
from image_dataset_manager.common.utils import generate_dataset_id

__all__ = [
    "BaseDatasetEntry",
    "BaseDatasetManifest",
    "DatasetRole",
    "ImageEntry",
]


class DatasetRole(str, Enum):
    """Dataset partition role."""

    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class ImageEntry(BaseModel):
    """Single image record referencing a registered parent dataset."""

    dataset_id: Annotated[
        str,
        Field(description="Identifier of the parent dataset."),
    ]
    rel_path: Annotated[
        Path,
        Field(description="Relative file path from the parent dataset root."),
    ]
    label_id: Annotated[
        int,
        Field(ge=0, description="Integer class ID matching manifest labels."),
    ]


class BaseDatasetEntry(BaseModel):
    """Base metadata for a registered dataset root."""

    dataset_id: Annotated[
        str,
        Field(
            description="Immutable unique identifier used as an internal anchor.",
        ),
    ] = Field(default_factory=generate_dataset_id)
    name: Annotated[
        str,
        Field(description="User-friendly dataset name."),
    ]
    path: Annotated[
        Path,
        Field(description="Absolute path to the dataset root directory."),
    ]

    @field_validator("path")
    @classmethod
    def resolve_path(cls, v: Path) -> Path:
        return v.resolve()


DatasetEntryT = TypeVar("DatasetEntryT", bound=BaseDatasetEntry)


class BaseDatasetManifest(BaseModel, Generic[DatasetEntryT]):
    """Common base class providing lookup, path resolution, relocation, and JSON I/O."""

    labels: Annotated[
        dict[int, str],
        Field(
            description="Canonical label mapping (label_id -> label_name).",
        ),
    ] = Field(default_factory=dict)
    datasets: Annotated[
        list[DatasetEntryT],
        Field(
            description="Registered datasets included in this manifest.",
        ),
    ] = Field(default_factory=list)
    images: Annotated[
        list[ImageEntry],
        Field(description="Image entries included in this manifest."),
    ] = Field(default_factory=list)

    # -----------------------------------------------------------------------
    # Properties & Lookups
    # -----------------------------------------------------------------------
    @property
    def dataset_map(self) -> dict[str, DatasetEntryT]:
        """Inverted mapping for O(1) dataset lookup by dataset_id."""
        return {ds.dataset_id: ds for ds in self.datasets}

    @property
    def label_to_idx(self) -> dict[str, int]:
        """Inverted mapping for O(1) label name to integer ID resolution."""
        return {name: idx for idx, name in self.labels.items()}

    # -----------------------------------------------------------------------
    # Path Resolution & Relocation
    # -----------------------------------------------------------------------
    def get_full_path(self, entry: ImageEntry) -> Path:
        """Resolve absolute filesystem path for an ImageEntry."""
        dataset = self.dataset_map.get(entry.dataset_id)
        if dataset is None:
            raise KeyError(f"Referenced dataset not found: {entry.dataset_id}")
        return dataset.path / entry.rel_path

    def relocate_dataset_path(
        self,
        identifier: str,
        new_path: Path | str,
    ) -> None:
        """Relocate dataset root path (e.g., after moving files across hosts/drives)."""
        resolved_path = Path(new_path).resolve()
        if not resolved_path.is_dir():
            raise NotADirectoryError(
                f"Target directory does not exist: {resolved_path}"
            )

        target_entry = next(
            (
                entry
                for entry in self.datasets
                if entry.dataset_id == identifier or entry.name == identifier
            ),
            None,
        )
        if target_entry is None:
            raise KeyError(f"Target dataset not found: {identifier}")

        target_entry.path = resolved_path

    # -----------------------------------------------------------------------
    # Common Image Queries
    # -----------------------------------------------------------------------
    def get_images(self, dataset_id: str) -> list[ImageEntry]:
        """Return all ImageEntry items belonging to the specified dataset_id."""
        return [img for img in self.images if img.dataset_id == dataset_id]

    # -----------------------------------------------------------------------
    # I/O Serialization
    # -----------------------------------------------------------------------
    def save(self, path: Path | str, indent: int = 2) -> None:
        """Serialize and save manifest to a JSON file."""
        json_data = self.model_dump_json(indent=indent)
        save_json(json_data=json_data, path=path)

    @classmethod
    def load(cls, path: Path | str) -> Self:
        """Load and validate manifest from a JSON file."""
        json_data = load_json(path)
        return cls.model_validate_json(json_data)

    # -----------------------------------------------------------------------
    # Serialization (keep `images` at the bottom of JSON for human readability)
    # -----------------------------------------------------------------------
    @model_serializer(mode="wrap")
    def _serialize_images_last(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if "images" in data:
            images = data.pop("images")
            data["images"] = images
        return data
