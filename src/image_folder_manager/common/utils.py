import uuid
from datetime import UTC, datetime

__all__ = [
    "generate_dataset_id",
    "get_current_time",
]


def get_current_time() -> str:
    """Return current UTC time in ISO 8601 format."""
    return datetime.now(UTC).isoformat()


def generate_dataset_id() -> str:
    """Generate a unique immutable identifier for datasets."""
    return f"ds_{uuid.uuid4().hex[:12]}"
