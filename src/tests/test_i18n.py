from __future__ import annotations

import string
from pathlib import Path

import pytest
from PySide6 import QtCore
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QLabel

from src.gui.components.canvas_widget import CanvasWidget
from src.gui.components.detect_panel import DetectPanel
from src.gui.components.explorer_panel import ExplorerPanel
from src.gui.components.floating_ai_bar import FloatingAiBar
from src.gui.components.inspector_panel import InspectorPanel
from src.gui.components.nav_rail import NavRail
from src.gui.components.playback_bar import PlaybackBar
from src.gui.components.top_bar import TopBar
from src.gui.controllers.model_controller import ModelController
from src.gui.dialogs.about_dialog import AboutDialog
from src.gui.dialogs.auto_annotate_dialog import AutoAnnotateDialog
from src.gui.dialogs.detect_dialog import DetectDialog
from src.gui.dialogs.image_resize_dialog import ImageResizeDialog
from src.gui.dialogs.image_split_dialog import ImageSplitDialog
from src.gui.dialogs.model_status_dialog import ModelStatusDialog
from src.gui.dialogs.refine_segmentation_dialog import RefineSegmentationDialog
from src.gui.dialogs.replace_class_dialog import ReplaceClassDialog
from src.gui.dialogs.shortcuts_dialog import ShortcutsDialog
from src.gui.dialogs.split_config_dialog import SplitConfigDialog
from src.gui.i18n import (
    DEFAULT_LANGUAGE,
    LANG_EN,
    LANG_ZH,
    SETTINGS_LANG_KEY,
    get_language,
    load_saved_language,
    normalize_language,
    set_language,
    tr,
)
from src.gui.main_window import MainWindow
from src.gui.translations import TRANSLATIONS


def _format_fields(template: str) -> set[str]:
    fields: set[str] = set()
    formatter = string.Formatter()
    for _, field_name, _, _ in formatter.parse(template):
        if field_name is not None:
            fields.add(field_name)
    return fields


def test_default_language_is_english():
    assert DEFAULT_LANGUAGE == LANG_EN
    assert get_language() == LANG_EN
    assert tr("nav.file") == "File"
    assert tr("topbar.mode_annotate") == "Annotate"


def test_normalize_language_variants():
    assert normalize_language(None) == LANG_EN
    assert normalize_language("") == LANG_EN
    assert normalize_language("en") == LANG_EN
    assert normalize_language("en-US") == LANG_EN
    assert normalize_language("en_GB") == LANG_EN
    assert normalize_language("zh") == LANG_ZH
    assert normalize_language("zh-CN") == LANG_ZH
    assert normalize_language("zh_cn") == LANG_ZH
    assert normalize_language("zh-Hans") == LANG_ZH
    assert normalize_language("fr-FR") == LANG_EN


def test_translation_catalog_key_and_placeholder_parity():
    en = TRANSLATIONS[LANG_EN]
    zh = TRANSLATIONS[LANG_ZH]

    en_keys = set(en.keys())
    zh_keys = set(zh.keys())
    assert en_keys == zh_keys, (
        f"Missing in zh_CN: {sorted(en_keys - zh_keys)}; "
        f"Missing in en: {sorted(zh_keys - en_keys)}"
    )

    for key in sorted(en_keys):
        assert en[key].strip(), f"Empty English string for {key}"
        assert zh[key].strip(), f"Empty Chinese string for {key}"
        assert _format_fields(en[key]) == _format_fields(zh[key]), (
            f"Placeholder mismatch for {key}: "
            f"en={_format_fields(en[key])} vs zh_CN={_format_fields(zh[key])}"
        )


def test_core_components_default_english_and_retranslate(qtbot):
    top = TopBar()
    nav = NavRail()
    exp = ExplorerPanel()
    insp = InspectorPanel()
    det = DetectPanel()
    pb = PlaybackBar()
    ai = FloatingAiBar()
    canvas = CanvasWidget()
    for w in (top, nav, exp, insp, det, pb, ai, canvas):
        qtbot.addWidget(w)

    # Default English
    assert top.lang_btn.text() == "EN / 中文"
    assert top.mode_annotate_btn.text() == "Annotate"
    assert top.mode_detect_btn.text() == "Detect"
    assert top.filter_all_btn.text() == "All 0"
    assert top.export_btn.text().strip() == "Export"
    assert nav._buttons["file"].text() == "File"
    assert exp._explorer_header.text() == "Explorer"
    assert exp._class_title.text() == "Classes"
    assert insp._tools_header.text() == "TOOLS"
    assert insp.select_all_btn.text() == "Select All"
    assert det._title_label.text() == "Detect Preview"
    assert pb.first_btn.toolTip() == "First Frame (Home)"
    assert ai.run_btn.text() == "Detect"
    assert canvas.import_btn.text() == "Import Media"

    # Switch to Simplified Chinese
    set_language(LANG_ZH, persist=False)
    for w in (top, nav, exp, insp, det, pb, ai, canvas):
        w.retranslate_ui()

    assert top.lang_btn.text() == "中文 / EN"
    assert top.mode_annotate_btn.text() == "Annotate 标注"
    assert top.mode_detect_btn.text() == "Detect 预览"
    assert top.filter_all_btn.text() == "全部 0"
    assert top.export_btn.text().strip() == "导出"
    assert nav._buttons["file"].text() == "文件"
    assert exp._explorer_header.text() == "资源管理器"
    assert exp._class_title.text() == "类别"
    assert insp._tools_header.text() == "工具 / TOOLS"
    assert insp.select_all_btn.text() == "全选"
    assert det._title_label.text() == "Detect 预览"
    assert pb.first_btn.toolTip() == "首帧 (Home)"
    assert ai.run_btn.text() == "运行检测"
    assert canvas.import_btn.text() == "导入影像"

    # Switch back to English
    set_language(LANG_EN, persist=False)
    for w in (top, nav, exp, insp, det, pb, ai, canvas):
        w.retranslate_ui()

    assert top.lang_btn.text() == "EN / 中文"
    assert top.filter_all_btn.text() == "All 0"
    assert nav._buttons["help"].text() == "Help"


def test_top_bar_mode_buttons_reserve_bold_width(qtbot):
    from PySide6.QtGui import QFont, QFontMetrics

    top = TopBar()
    qtbot.addWidget(top)

    for lang in (LANG_EN, LANG_ZH):
        set_language(lang, persist=False)
        top.retranslate_ui()
        for btn in (top.mode_annotate_btn, top.mode_detect_btn):
            font = QFont(btn.font())
            font.setPixelSize(13)
            font.setBold(True)
            needed = QFontMetrics(font).horizontalAdvance(btn.text())
            assert btn.minimumWidth() >= needed + 24, (
                f"{lang} button '{btn.text()}' minWidth={btn.minimumWidth()} < needed+24 ({needed + 24})"
            )


def test_main_window_live_language_switch(qtbot, monkeypatch):
    monkeypatch.setattr(ModelController, "load_grounding_dino", lambda self, root: False)
    store: dict[str, str] = {}

    class _FakeSettings:
        def __init__(self, *_args, **_kwargs):
            pass

        def value(self, key, default=None):
            return store.get(key, default)

        def setValue(self, key, value):
            store[key] = value

        def sync(self):
            pass

    monkeypatch.setattr(QtCore, "QSettings", _FakeSettings)

    win = MainWindow()
    qtbot.addWidget(win)

    assert get_language() == LANG_EN
    assert win.top_bar.lang_btn.text() == "EN / 中文"
    assert win._lang_en_action.isChecked() is True
    assert win.nav_rail._menus["file"].title() == "File"
    assert win.nav_rail._buttons["file"].text() == "File"

    # Click single language toggle button -> switches immediately to Simplified Chinese
    win.top_bar.lang_btn.click()
    assert get_language() == LANG_ZH
    assert win.top_bar.lang_btn.text() == "中文 / EN"
    assert store.get(SETTINGS_LANG_KEY) == LANG_ZH
    assert win._lang_zh_action.isChecked() is True
    assert win.nav_rail._menus["file"].title() == "文件"
    assert win.nav_rail._buttons["file"].text() == "文件"
    assert win.inspector.select_all_btn.text() == "全选"
    assert win.canvas.import_btn.text() == "导入影像"

    # Click the same button again -> switches immediately back to English
    win.top_bar.lang_btn.click()
    assert get_language() == LANG_EN
    assert win.top_bar.lang_btn.text() == "EN / 中文"
    assert store.get(SETTINGS_LANG_KEY) == LANG_EN
    assert win._lang_en_action.isChecked() is True
    assert win.nav_rail._menus["file"].title() == "File"
    assert win.nav_rail._buttons["file"].text() == "File"
    assert win.inspector.select_all_btn.text() == "Select All"
    assert win.canvas.import_btn.text() == "Import Media"


def test_dialogs_render_english_and_chinese(qtbot, tmp_path: Path):
    class _FakeModelCtrl:
        def get_model_status(self):
            return {"grounding_dino": True, "sam3": False, "onnx_yolo": False}

        def get_sam_model(self):
            return None

        def get_loaded_detector(self):
            return None

        def get_active_detector(self):
            return None

    img = QImage(32, 32, QImage.Format_RGB32)
    files = [tmp_path / "a.jpg", tmp_path / "b.jpg"]

    def _build_all():
        return [
            AboutDialog(),
            ShortcutsDialog(),
            ModelStatusDialog(_FakeModelCtrl()),
            ReplaceClassDialog({0: "car", 1: "person"}),
            SplitConfigDialog(10),
            AutoAnnotateDialog(None, None, _FakeModelCtrl(), batch_mode=True, image_files=files),
            DetectDialog(img, model_ctrl=_FakeModelCtrl()),
            ImageResizeDialog(),
            ImageSplitDialog(),
            RefineSegmentationDialog(_FakeModelCtrl(), []),
        ]

    # English default
    set_language(LANG_EN, persist=False)
    for dlg in _build_all():
        qtbot.addWidget(dlg)
        title = dlg.windowTitle()
        assert all(not ("\u4e00" <= ch <= "\u9fff") for ch in title), f"Non-EN title: {title}"

    # Simplified Chinese
    set_language(LANG_ZH, persist=False)
    zh_dialogs = _build_all()
    for dlg in zh_dialogs:
        qtbot.addWidget(dlg)
    assert zh_dialogs[0].windowTitle() == "关于 VisionForge"
    assert zh_dialogs[1].windowTitle() == "键盘快捷键"
    assert zh_dialogs[2].windowTitle() == "模型状态"
    assert zh_dialogs[3].windowTitle() == "批量替换类别标签"
    assert zh_dialogs[4].windowTitle() == "数据集划分配置"
    assert zh_dialogs[5].windowTitle() == "自动标注图像"
    assert "检测预览" in zh_dialogs[6].windowTitle()
    assert zh_dialogs[7].windowTitle() == "图片缩放"
    assert zh_dialogs[8].windowTitle() == "图片切分"
    assert zh_dialogs[9].windowTitle() == "批量补分割"
    zh_about_text = "\n".join(lbl.text() for lbl in zh_dialogs[0].findChildren(QLabel))
    assert "反馈交流与技术支持" in zh_about_text


def test_qsettings_load_saved_language_roundtrip(monkeypatch):
    store: dict[str, str] = {}

    class _FakeSettings:
        def __init__(self, *_args, **_kwargs):
            pass

        def value(self, key, default=None):
            return store.get(key, default)

        def setValue(self, key, value):
            store[key] = value

        def sync(self):
            pass

    monkeypatch.setattr(QtCore, "QSettings", _FakeSettings)

    assert load_saved_language() == LANG_EN
    set_language(LANG_ZH, persist=True)
    assert store[SETTINGS_LANG_KEY] == LANG_ZH

    set_language(LANG_EN, persist=False)
    assert get_language() == LANG_EN
    assert load_saved_language() == LANG_ZH
    assert get_language() == LANG_ZH
