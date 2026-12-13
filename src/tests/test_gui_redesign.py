from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QImage

from src.gui.components.explorer_panel import ExplorerPanel
from src.gui.components.floating_ai_bar import FloatingAiBar
from src.gui.components.inspector_panel import InspectorPanel
from src.gui.components.top_bar import TopBar
from src.gui.dialogs.about_dialog import AboutDialog
from src.gui.dialogs.model_status_dialog import ModelStatusDialog
from src.gui.dialogs.replace_class_dialog import ReplaceClassDialog
from src.gui.dialogs.shortcuts_dialog import ShortcutsDialog
from src.gui.dialogs.split_config_dialog import SplitConfigDialog
from src.gui.models.project_document import Annotation
from src.gui.styles.theme_tokens import (
    ACCENT_CINNABAR,
    ACCENT_JADE,
    BG_CANVAS,
    BG_PAPER,
    class_color_hex,
    class_color_rgb,
)
from src.gui.utils.drop_paths import classify_dropped_paths
from src.product_config import get_product_config

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_product_config_points_to_archival_paper_and_brand_assets():
    cfg = get_product_config()
    assert cfg.stylesheet_relpath == "src/gui/styles/archival_paper.qss"
    assert (_REPO_ROOT / cfg.stylesheet_relpath).is_file()
    assert (_REPO_ROOT / cfg.icon_relpath).is_file()
    assert (_REPO_ROOT / cfg.app_icon_relpath).is_file()
    assert (_REPO_ROOT / cfg.logo_filename).is_file()
    qss = (_REPO_ROOT / cfg.stylesheet_relpath).read_text(encoding="utf-8")
    assert BG_PAPER in qss
    assert ACCENT_CINNABAR in qss
    assert ACCENT_JADE in qss
    assert BG_CANVAS != BG_PAPER


def test_theme_tokens_class_colors_lead_with_cinnabar_and_jade():
    assert class_color_rgb(0) == (200, 62, 43)
    assert class_color_hex(0) == ACCENT_CINNABAR
    assert class_color_rgb(1) == (45, 106, 79)
    assert class_color_hex(1) == ACCENT_JADE


def test_classify_dropped_paths_priority(tmp_path: Path):
    proj = tmp_path / "work.gsproj"
    proj.write_text("{}", encoding="utf-8")
    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"0")
    img_b = tmp_path / "b.png"
    img_a = tmp_path / "a.jpg"
    img_b.write_bytes(b"0")
    img_a.write_bytes(b"0")
    sub = tmp_path / "folder"
    sub.mkdir()
    txt = tmp_path / "readme.txt"
    txt.write_text("hi", encoding="utf-8")

    exts = {".jpg", ".png"}
    assert classify_dropped_paths([img_a, proj], exts) == ("project", [proj])
    assert classify_dropped_paths([img_a, vid], exts) == ("video", [vid])
    assert classify_dropped_paths([sub, img_a], exts) == ("directory", [sub])
    assert classify_dropped_paths([img_b, img_a], exts) == ("images", [img_a, img_b])
    assert classify_dropped_paths([txt], exts) == ("none", [])


def test_top_bar_counts_mode_and_dirty(qtbot):
    bar = TopBar()
    qtbot.addWidget(bar)
    bar.set_filter_counts(12, 3, 2)
    assert "12" in bar.filter_all_btn.text()
    assert "3" in bar.filter_unannotated_btn.text()
    assert "2" in bar.filter_low_conf_btn.text()

    modes = []
    bar.mode_changed.connect(modes.append)
    bar.mode_detect_btn.click()
    assert modes == ["detect"]
    bar.set_dirty(True)
    assert bar.save_btn.property("dirty") == "true"
    bar.set_device("cuda")
    assert "GPU" in bar.device_label.text()


def test_floating_ai_bar_states_and_signal(qtbot):
    bar = FloatingAiBar()
    qtbot.addWidget(bar)
    assert bar.run_btn.isEnabled() is False

    bar.set_has_image(True)
    assert bar.run_btn.isEnabled() is True
    bar.set_prompt("person, car")
    bar.conf_slider.setValue(40)
    bar.sam_switch.setChecked(True)

    emitted = []
    bar.run_requested.connect(lambda p, c, s: emitted.append((p, c, s)))
    bar.run_btn.click()
    assert emitted == [("person, car", 0.4, True)]

    bar.set_closed_set_mode(True)
    assert bar.prompt_input.isEnabled() is False
    bar.set_busy(True)
    assert bar.run_btn.isEnabled() is False


def test_explorer_panel_filtering(qtbot, tmp_path: Path):
    panel = ExplorerPanel()
    qtbot.addWidget(panel)
    files = []
    for name in ("f0.png", "f1.png", "f2.png"):
        p = tmp_path / name
        QImage(16, 16, QImage.Format_RGB32).save(str(p))
        files.append(p)

    anns = {
        0: [Annotation(id=1, class_id=0, confidence=0.9, bbox=(0.5, 0.5, 0.2, 0.2))],
        1: [],
        2: [Annotation(id=2, class_id=0, confidence=0.3, bbox=(0.5, 0.5, 0.2, 0.2))],
    }
    panel.set_files(files, split_map={0: "train", 2: "val"}, frame_annotations=anns, filter_mode="all")
    assert panel.file_list.count() == 3

    panel.set_files(files, frame_annotations=anns, filter_mode="unannotated")
    assert panel.file_list.count() == 1
    assert panel.file_list.item(0).text() == "f1.png"

    panel.set_files(files, frame_annotations=anns, filter_mode="low_conf", low_conf_threshold=0.5)
    assert panel.file_list.count() == 1
    assert panel.file_list.item(0).text() == "f2.png"


def test_inspector_panel_tools_and_visibility_toggle(qtbot):
    panel = InspectorPanel()
    qtbot.addWidget(panel)

    selected_tools = []
    info_tools = []
    vis_events = []
    panel.tool_selected.connect(selected_tools.append)
    panel.format_tool_info_requested.connect(info_tools.append)
    panel.visibility_toggled.connect(lambda aid, vis: vis_events.append((aid, vis)))

    panel._tool_buttons["sam_click"].click()
    panel._tool_buttons["obb"].click()
    assert selected_tools == ["sam_click"]
    assert info_tools == ["obb"]

    ann = Annotation(id=7, class_id=0, confidence=0.85, bbox=(0.5, 0.5, 0.2, 0.3), visible=True)
    panel.update_annotation_list([ann], {0: "car"})
    assert panel.annotation_list.count() == 1
    row_widget = panel.annotation_list.itemWidget(panel.annotation_list.item(0))
    row_widget.eye_btn.click()
    assert vis_events == [(7, False)]

    panel.update_split_stats(4, 1, 2)
    assert panel._split_train_label.text() == "Train: 4"
    assert panel._split_val_label.text() == "Val: 1"
    assert panel._split_test_label.text() == "Test: 2"


def test_secondary_dialogs_instantiate_cleanly(qtbot):
    class _FakeModelCtrl:
        def get_model_status(self):
            return {"grounding_dino": True, "sam3": False, "onnx_yolo": False}

        def get_sam_model(self):
            return None

    for dlg in (
        AboutDialog(),
        ShortcutsDialog(),
        ModelStatusDialog(_FakeModelCtrl()),
        SplitConfigDialog(10),
        ReplaceClassDialog({0: "car", 1: "person"}),
    ):
        qtbot.addWidget(dlg)
        assert dlg.windowTitle()
