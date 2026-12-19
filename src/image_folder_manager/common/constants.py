from typing import Final

__all__ = [
    "CONFIG_FILENAME",
    "DEFAULT_IMAGE_EXTENSIONS",
    "DEFAULT_SEED",
    "DEFAULT_TEST_SIZE",
    "DEFAULT_USAGE_SIZE",
    "DEFAULT_VAL_SIZE",
    "MANIFESTS_DIRNAME",
    "SOURCE_MANIFEST_FILENAME",
    "TEST_MANIFEST_FILENAME",
    "TRAIN_MANIFEST_FILENAME",
    "VAL_MANIFEST_FILENAME",
]

CONFIG_FILENAME: Final[str] = "dataset_config.json"
MANIFESTS_DIRNAME: Final[str] = "dataset_manifests"

SOURCE_MANIFEST_FILENAME: Final[str] = "source.json"
TRAIN_MANIFEST_FILENAME: Final[str] = "train.json"
VAL_MANIFEST_FILENAME: Final[str] = "val.json"
TEST_MANIFEST_FILENAME: Final[str] = "test.json"

DEFAULT_IMAGE_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
        ".tiff",
        ".tif",
    }
)

DEFAULT_USAGE_SIZE: Final[float] = 1.0
DEFAULT_VAL_SIZE: Final[float] = 0.2
DEFAULT_TEST_SIZE: Final[float] = 0.2
DEFAULT_SEED: Final[int] = 42
