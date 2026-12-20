from pathlib import Path
from typing import Annotated, Self

from pydantic import BaseModel, Field, field_serializer, field_validator

from image_dataset_manager.common.constants import (
    DEFAULT_IMAGE_EXTENSIONS,
    DEFAULT_SEED,
    DEFAULT_TEST_SIZE,
    DEFAULT_USAGE_SIZE,
    DEFAULT_VAL_SIZE,
)
from image_dataset_manager.common.io import load_json, save_json

__all__ = [
    "DatasetConfig",
    "SplitConfig",
]


class SplitConfig(BaseModel):
    """Global sampling and splitting configuration stored in DatasetConfig."""

    usage_size: Annotated[
        float | int,
        Field(
            gt=0,
            description=(
                "Global sampling budget before splitting: stratified fraction if float <= 1.0, "
                "or fixed sample count per class if int >= 1."
            ),
        ),
    ] = Field(default=DEFAULT_USAGE_SIZE)
    val_size: Annotated[
        float | int,
        Field(
            gt=0,
            description=(
                "Validation size: stratified fraction if < 1.0, "
                "or fixed sample count per class if >= 1."
            ),
        ),
    ] = Field(default=DEFAULT_VAL_SIZE)
    test_size: Annotated[
        float | int,
        Field(
            gt=0,
            description=(
                "Test size: stratified fraction if < 1.0, "
                "or fixed sample count per class if >= 1."
            ),
        ),
    ] = Field(default=DEFAULT_TEST_SIZE)
    seed: Annotated[
        int,
        Field(description="Random seed for deterministic sampling/splitting."),
    ] = Field(default=DEFAULT_SEED)


class DatasetConfig(BaseModel):
    """Workspace state holding lock flag, image extensions, and default split configuration."""

    is_locked: Annotated[
        bool,
        Field(
            description=(
                "When True, freezes image_extensions, default_split_config, train and val "
                "manifest files to preserve model training reproducibility."
            ),
        ),
    ] = Field(default=False)
    image_extensions: Annotated[
        set[str],
        Field(
            description="Allowed lowercase image file extensions (with leading dot) scanned in this workspace.",
        ),
    ] = Field(default_factory=lambda: set(DEFAULT_IMAGE_EXTENSIONS))
    default_split_config: Annotated[
        SplitConfig,
        Field(
            description="Default sampling and splitting parameters.",
        ),
    ] = Field(default_factory=SplitConfig)

    # -----------------------------------------------------------------------
    # I/O Serialization
    # -----------------------------------------------------------------------
    def save(self, path: Path | str, *, indent: int = 2) -> None:
        """Serialize and save dataset configuration to a JSON file."""
        json_data = self.model_dump_json(indent=indent)
        save_json(json_data=json_data, path=path)

    @classmethod
    def load(cls, path: Path | str) -> Self:
        """Load and validate dataset configuration from a JSON file."""
        config_path = Path(path).resolve()
        json_data = load_json(config_path)
        return cls.model_validate_json(json_data)

    @field_serializer("image_extensions")
    def serialize_extensions(self, v: set[str]) -> list[str]:
        return sorted(v)

    # -----------------------------------------------------------------------
    # Validators
    # -----------------------------------------------------------------------
    @field_validator("image_extensions")
    @classmethod
    def normalize_extensions(cls, v: set[str]) -> set[str]:
        normalized = {
            ext.strip().lower()
            if ext.strip().startswith(".")
            else f".{ext.strip().lower()}"
            for ext in v
            if ext.strip()
        }
        if not normalized:
            raise ValueError("image_extensions must not be empty.")
        return normalized
