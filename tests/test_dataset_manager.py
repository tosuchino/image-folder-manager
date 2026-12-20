import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from image_dataset_manager.api.dataset import (
    DatasetConfig,
    DatasetManager,
    DatasetRole,
    SplitConfig,
)


def _create_image_folder(
    root: Path,
    structure: dict[str, list[str]],
) -> Path:
    """Create a dummy ImageFolder directory structure with empty files."""
    root.mkdir(parents=True, exist_ok=True)
    for class_name, filenames in structure.items():
        class_dir = root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for fname in filenames:
            (class_dir / fname).write_bytes(b"fake-image-bytes")
    return root


# ---------------------------------------------------------------------------
# 1. DatasetConfig & image_extensions Tests
# ---------------------------------------------------------------------------


def test_dataset_config_extensions_normalization_and_sorting(tmp_path: Path) -> None:
    cfg = DatasetConfig(image_extensions={"  PNG ", "jpg", ".Jpeg", "   "})
    assert cfg.image_extensions == {".png", ".jpg", ".jpeg"}

    cfg_path = tmp_path / "dataset_config.json"
    cfg.save(cfg_path)

    raw_json = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert raw_json["image_extensions"] == [".jpeg", ".jpg", ".png"]

    loaded = DatasetConfig.load(cfg_path)
    assert loaded.image_extensions == {".jpeg", ".jpg", ".png"}


def test_dataset_config_empty_extensions_raises() -> None:
    with pytest.raises(ValidationError, match="must not be empty"):
        DatasetConfig(image_extensions={"", "   "})


def test_workspace_persists_image_extensions_and_filters_scan(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws"
    ds_dir = _create_image_folder(
        tmp_path / "ds_a",
        {
            "ok": ["01.png", "02.jpg", "03.bmp"],
            "ng": ["01.PNG", "02.txt"],
        },
    )

    manager = DatasetManager.initialize(
        workspace_dir=ws_dir,
        image_extensions={"png", "  .bmp "},
    )
    manager.add_dataset(name="ds_a", path=ds_dir, roles={DatasetRole.TRAIN})
    manager.save()

    reloaded = DatasetManager.load(ws_dir)
    assert reloaded.config.image_extensions == {".png", ".bmp"}
    assert len(reloaded.source_manifest.images) == 3


# ---------------------------------------------------------------------------
# 2. Lock Control & Predicate Methods Tests
# ---------------------------------------------------------------------------


def test_is_locked_is_read_only_property(tmp_path: Path) -> None:
    manager = DatasetManager.initialize(workspace_dir=tmp_path / "ws")
    assert manager.is_locked is False

    with pytest.raises(AttributeError):
        manager.is_locked = True  # type: ignore[misc]

    manager.lock()
    assert manager.is_locked is True

    manager.unlock()
    assert manager.is_locked is False


def test_lock_blocks_config_and_train_val_but_allows_test(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws"
    ds_tv = _create_image_folder(
        tmp_path / "ds_tv",
        {
            "ok": [f"ok_{i}.png" for i in range(10)],
            "ng": [f"ng_{i}.png" for i in range(10)],
        },
    )
    ds_test = _create_image_folder(
        tmp_path / "ds_test",
        {
            "ok": [f"ok_{i}.png" for i in range(5)],
            "ng": [f"ng_{i}.png" for i in range(5)],
        },
    )

    manager = DatasetManager.initialize(
        workspace_dir=ws_dir,
        split_config=SplitConfig(usage_size=1.0, val_size=0.2, test_size=0.2, seed=42),
    )
    manager.add_dataset("ds_tv", ds_tv, roles={DatasetRole.TRAIN, DatasetRole.VAL})
    manager.lock()
    manager.save()

    # Public validate functions
    assert manager.can_edit_roles({DatasetRole.TEST}) is True
    assert manager.can_edit_roles({DatasetRole.TRAIN}) is False
    assert manager.can_edit_roles({DatasetRole.VAL}) is False
    assert manager.can_edit_roles({DatasetRole.TRAIN, DatasetRole.TEST}) is False

    # Raises under the lock state
    with pytest.raises(RuntimeError, match="locked"):
        manager.set_image_extensions({".png"})
    with pytest.raises(RuntimeError, match="locked"):
        manager.set_default_split_config(SplitConfig())

    # TRAIN / VAL under the lock state
    with pytest.raises(RuntimeError, match="locked"):
        manager.remove_dataset("ds_tv")
    with pytest.raises(RuntimeError, match="locked"):
        manager.rescan_dataset("ds_tv")
    with pytest.raises(RuntimeError, match="locked"):
        manager.update_dataset("ds_tv", roles={DatasetRole.TEST})

    train_before = manager.get_role_manifest(DatasetRole.TRAIN).model_dump()
    val_before = manager.get_role_manifest(DatasetRole.VAL).model_dump()

    # Can edit TEST datasets even under the lock state
    manager.add_dataset("ds_test", ds_test, roles={DatasetRole.TEST})
    assert len(manager.get_role_manifest(DatasetRole.TEST).images) == 10
    assert manager.get_role_manifest(DatasetRole.TRAIN).model_dump() == train_before
    assert manager.get_role_manifest(DatasetRole.VAL).model_dump() == val_before

    manager.remove_dataset("ds_test")
    assert len(manager.get_role_manifest(DatasetRole.TEST).images) == 0


# ---------------------------------------------------------------------------
# 3. Name Availability & Rename Tests
# ---------------------------------------------------------------------------


def test_name_availability_and_self_rename(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws"
    ds_a = _create_image_folder(tmp_path / "ds_a", {"ok": ["1.png"], "ng": ["2.png"]})
    ds_b = _create_image_folder(tmp_path / "ds_b", {"ok": ["1.png"], "ng": ["2.png"]})

    manager = DatasetManager.initialize(workspace_dir=ws_dir)
    entry_a = manager.add_dataset("alpha", ds_a, roles={DatasetRole.TRAIN})
    manager.add_dataset("beta", ds_b, roles={DatasetRole.TEST})

    assert manager.is_name_available("alpha") is False
    assert manager.is_name_available("alpha", exclude_id=entry_a.dataset_id) is True
    assert manager.is_name_available("gamma") is True

    # Multiple registration error
    with pytest.raises(ValueError, match="already registered"):
        manager.add_dataset("alpha", ds_b, roles={DatasetRole.TEST})

    # Not allowed to rename to existing names
    with pytest.raises(ValueError, match="already registered"):
        manager.rename_dataset("alpha", "beta")

    # Allowed to rename to the same name
    manager.rename_dataset("alpha", "alpha")
    # Reflect changes to the manifest
    manager.rename_dataset("alpha", "alpha_v2")
    assert manager.get_role_manifest(DatasetRole.TRAIN).datasets[0].name == "alpha_v2"


# ---------------------------------------------------------------------------
# 4. strict_labels Tests
# ---------------------------------------------------------------------------


def test_strict_labels_rejects_unknown_class(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws"
    ds_a = _create_image_folder(tmp_path / "ds_a", {"ok": ["1.png"], "ng": ["2.png"]})
    ds_b = _create_image_folder(
        tmp_path / "ds_b",
        {"ok": ["1.png"], "ng": ["2.png"], "warn": ["3.png"]},
    )

    manager = DatasetManager.initialize(workspace_dir=ws_dir)
    manager.add_dataset("ds_a", ds_a, roles={DatasetRole.TRAIN})

    with pytest.raises(ValueError):
        manager.add_dataset("ds_b", ds_b, roles={DatasetRole.VAL})


# ---------------------------------------------------------------------------
# 5. All 8 Role Combinations Partitioning Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("roles", "expected_active_roles"),
    [
        (set(), set()),
        ({DatasetRole.TRAIN}, {DatasetRole.TRAIN}),
        ({DatasetRole.VAL}, {DatasetRole.VAL}),
        ({DatasetRole.TEST}, {DatasetRole.TEST}),
        ({DatasetRole.TRAIN, DatasetRole.VAL}, {DatasetRole.TRAIN, DatasetRole.VAL}),
        ({DatasetRole.TRAIN, DatasetRole.TEST}, {DatasetRole.TRAIN, DatasetRole.TEST}),
        ({DatasetRole.VAL, DatasetRole.TEST}, {DatasetRole.VAL, DatasetRole.TEST}),
        (
            {DatasetRole.TRAIN, DatasetRole.VAL, DatasetRole.TEST},
            {DatasetRole.TRAIN, DatasetRole.VAL, DatasetRole.TEST},
        ),
    ],
)
def test_all_8_role_combinations(
    tmp_path: Path,
    roles: set[DatasetRole],
    expected_active_roles: set[DatasetRole],
) -> None:
    ws_dir = tmp_path / "ws"
    ds_dir = _create_image_folder(
        tmp_path / "ds",
        {
            "ok": [f"ok_{i}.png" for i in range(10)],
            "ng": [f"ng_{i}.png" for i in range(10)],
        },
    )

    manager = DatasetManager.initialize(
        workspace_dir=ws_dir,
        split_config=SplitConfig(usage_size=1.0, val_size=0.2, test_size=0.2, seed=42),
    )
    manager.add_dataset("ds", ds_dir, roles=roles)

    for role in DatasetRole:
        manifest = manager.get_role_manifest(role)
        if role in expected_active_roles:
            assert len(manifest.images) > 0, f"Expected images for role {role}"
        else:
            assert len(manifest.images) == 0, f"Expected empty manifest for role {role}"
