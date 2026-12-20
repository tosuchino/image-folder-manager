from pathlib import Path

__all__ = [
    "load_json",
    "save_json",
]


def save_json(json_data: str, path: Path | str, encoding: str = "utf-8") -> None:
    """Serialize and save manifest to a JSON file."""
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json_data, encoding=encoding)


def load_json(path: Path | str, encoding: str = "utf-8") -> str:
    """Load and validate manifest from a JSON file."""
    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {source_path}")
    return source_path.read_text(encoding=encoding)
