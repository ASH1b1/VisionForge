from __future__ import annotations

import shutil
import sys
from pathlib import Path

from src.gui.dialogs.about_dialog import AboutDialog
from src.product_config import get_product_config
from src.runtime_paths import (
    get_app_dir,
    get_bundle_root,
    is_frozen,
    resolve_bundled_path,
    resolve_model_subpath,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_source_mode_roots():
    assert is_frozen() is False
    assert get_bundle_root() == _REPO_ROOT
    assert get_app_dir() == _REPO_ROOT
    assert resolve_bundled_path("assets/visionforge.ico") == _REPO_ROOT / "assets" / "visionforge.ico"


def test_app_version_is_release_1_0_0():
    assert get_product_config().app_version == "1.0.0"


def test_frozen_mode_separates_bundle_and_external_models(monkeypatch, tmp_path: Path):
    app_dir = tmp_path / "VisionForge"
    meipass_dir = app_dir / "_internal"
    (meipass_dir / "assets").mkdir(parents=True)
    (meipass_dir / "assets" / "visionforge.ico").write_bytes(b"ico")
    (meipass_dir / "models" / "sam3" / "sam3").mkdir(parents=True)
    (meipass_dir / "models" / "sam3" / "sam3" / "sam3.pt").write_bytes(b"internal")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(meipass_dir), raising=False)
    monkeypatch.setattr(sys, "executable", str(app_dir / "VisionForge.exe"))
    monkeypatch.delenv("VISIONFORGE_MODELS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)

    assert is_frozen() is True
    assert get_bundle_root() == meipass_dir.resolve()
    assert get_app_dir() == app_dir.resolve()
    assert resolve_bundled_path("assets/visionforge.ico") == (meipass_dir / "assets" / "visionforge.ico").resolve()

    # Missing model defaults to <exe_dir>/models/... (not _internal/models/...)
    missing = resolve_model_subpath("grounding_dino", "snapshots", "abc")
    assert missing == (app_dir / "models" / "grounding_dino" / "snapshots" / "abc").resolve()

    # Existing fallback inside _internal/models works if external does not exist yet
    assert resolve_model_subpath("sam3", "sam3", "sam3.pt") == (
        meipass_dir / "models" / "sam3" / "sam3" / "sam3.pt"
    ).resolve()

    # External <exe_dir>/models takes priority over _internal/models
    ext_sam = app_dir / "models" / "sam3" / "sam3" / "sam3.pt"
    ext_sam.parent.mkdir(parents=True, exist_ok=True)
    ext_sam.write_bytes(b"external")
    assert resolve_model_subpath("sam3", "sam3", "sam3.pt") == ext_sam.resolve()

    # Environment variable override takes top priority
    env_models = tmp_path / "custom_models"
    env_sam = env_models / "sam3" / "sam3" / "sam3.pt"
    env_sam.parent.mkdir(parents=True, exist_ok=True)
    env_sam.write_bytes(b"env")
    monkeypatch.setenv("VISIONFORGE_MODELS_DIR", str(env_models))
    assert resolve_model_subpath("sam3", "sam3", "sam3.pt") == env_sam.resolve()


def test_about_dialog_loads_brand_assets_when_frozen(qtbot, monkeypatch, tmp_path: Path):
    app_dir = tmp_path / "VisionForge"
    meipass_dir = app_dir / "_internal"
    (meipass_dir / "src" / "gui" / "resources").mkdir(parents=True)
    (meipass_dir / "assets").mkdir(parents=True)
    shutil.copy2(_REPO_ROOT / "src" / "gui" / "resources" / "app_icon.png", meipass_dir / "src" / "gui" / "resources" / "app_icon.png")
    shutil.copy2(_REPO_ROOT / "assets" / "公众号.png", meipass_dir / "assets" / "公众号.png")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(meipass_dir), raising=False)
    monkeypatch.setattr(sys, "executable", str(app_dir / "VisionForge.exe"))

    dlg = AboutDialog()
    qtbot.addWidget(dlg)
    assert dlg._load_logo() is not None
    assert dlg._load_wechat_qr() is not None
    assert dlg.qr_label.pixmap() is not None and not dlg.qr_label.pixmap().isNull()
