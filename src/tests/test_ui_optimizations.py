from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QAbstractItemView

from src.gui.components.explorer_panel import ExplorerPanel
from src.gui.components.model_load_progress import ModelLoadBanner
from src.gui.controllers.model_controller import ModelController
from src.gui.dialogs.auto_annotate_dialog import AutoAnnotateDialog
from src.gui.dialogs.model_status_dialog import ModelStatusDialog
from src.gui.dialogs.process_video_dialog import ProcessVideoDialog
from src.gui.dialogs.refine_segmentation_dialog import RefineSegmentationDialog
from src.gui.i18n import LANG_EN, LANG_ZH, set_language
from src.gui.main_window import MainWindow
from src.gui.models.project_document import Annotation, ProjectDocument


def _save_dummy_image(path: Path) -> Path:
    img = QImage(24, 24, QImage.Format_RGB32)
    img.fill(0xFF88AA66)
    assert img.save(str(path))
    return path


# ---------------------------------------------------------------------------
# 1. Progress bar occlusion fixes
# ---------------------------------------------------------------------------


def test_auto_annotate_progress_bar_not_occluded(qtbot, tmp_path: Path):
    files = [_save_dummy_image(tmp_path / f"img_{i}.png") for i in range(4)]
    dlg = AutoAnnotateDialog(
        grounding_model=None,
        sam_model=None,
        model_ctrl=None,
        batch_mode=True,
        image_files=files,
        project_class_names={0: "person"},
    )
    qtbot.addWidget(dlg)

    assert dlg.progress_bar.isTextVisible() is False
    assert dlg.progress_bar.height() >= 8
    assert dlg.progress_bar.isHidden() is True
    assert dlg.progress_pct_label.isHidden() is True

    dlg._on_batch_progress(7, 80)
    assert dlg.progress_bar.minimum() == 0
    assert dlg.progress_bar.maximum() == 80
    assert dlg.progress_bar.value() == 7
    assert dlg.progress_pct_label.text() == "9%"
    assert dlg.progress_pct_label.isHidden() is False

    dlg._restore_controls()
    assert dlg.progress_bar.isHidden() is True
    assert dlg.progress_pct_label.isHidden() is True


def test_sibling_dialogs_disable_thin_progress_bar_text(qtbot, tmp_path: Path):
    vid_path = tmp_path / "sample.mp4"
    vid_path.write_bytes(b"")
    video_dlg = ProcessVideoDialog(str(vid_path), model=None)
    qtbot.addWidget(video_dlg)
    assert video_dlg.progress_bar.isTextVisible() is False

    refine_dlg = RefineSegmentationDialog(model_ctrl=None, jobs=[])
    qtbot.addWidget(refine_dlg)
    assert refine_dlg._progress_bar.isTextVisible() is False


# ---------------------------------------------------------------------------
# 2. Explorer Add / Delete / Undo dataset management
# ---------------------------------------------------------------------------


def test_explorer_panel_dataset_buttons_selection_and_i18n(qtbot, tmp_path: Path):
    set_language(LANG_EN, persist=False)
    panel = ExplorerPanel()
    qtbot.addWidget(panel)

    assert panel.file_list.selectionMode() == QAbstractItemView.ExtendedSelection
    assert panel.add_dataset_btn.text() == "Add"
    assert panel.delete_dataset_btn.text() == "Delete"
    assert panel.undo_dataset_btn.text() == "Undo"
    assert panel.delete_dataset_btn.isEnabled() is False
    assert panel.undo_dataset_btn.isEnabled() is False

    files = [_save_dummy_image(tmp_path / f"f{i}.png") for i in range(3)]
    panel.set_files(files)
    assert panel.delete_dataset_btn.isEnabled() is False

    panel.file_list.item(0).setSelected(True)
    panel.file_list.item(2).setSelected(True)
    assert panel.get_selected_frame_indices() == [0, 2]
    assert panel.delete_dataset_btn.isEnabled() is True

    emitted_deletes = []
    emitted_adds = []
    emitted_undos = []
    panel.dataset_delete_requested.connect(emitted_deletes.append)
    panel.dataset_add_requested.connect(lambda: emitted_adds.append(True))
    panel.dataset_undo_requested.connect(lambda: emitted_undos.append(True))

    panel.add_dataset_btn.click()
    panel.delete_dataset_btn.click()
    panel.set_dataset_undo_enabled(True)
    panel.undo_dataset_btn.click()
    assert emitted_adds == [True]
    assert emitted_deletes == [[0, 2]]
    assert emitted_undos == [True]

    set_language(LANG_ZH, persist=False)
    panel.retranslate_ui()
    assert panel.add_dataset_btn.text() == "添加"
    assert panel.delete_dataset_btn.text() == "删除"
    assert panel.undo_dataset_btn.text() == "撤销"
    set_language(LANG_EN, persist=False)


def test_project_document_append_remove_and_undo():
    doc = ProjectDocument()
    p0 = Path("a.png")
    p1 = Path("b.png")
    p2 = Path("c.png")
    p3 = Path("d.png")

    doc.replace_data(
        image_files=[p0, p1],
        frame_annotations={
            0: [Annotation(id=1, class_id=0, confidence=0.9, bbox=(0.5, 0.5, 0.2, 0.2))],
            1: [Annotation(id=2, class_id=0, confidence=0.8, bbox=(0.3, 0.3, 0.1, 0.1))],
        },
        class_names={0: "car"},
        split_map={0: "train", 1: "val"},
        current_frame_index=0,
    )
    doc.add_annotation(0, (0.2, 0.2, 0.1, 0.1))  # records per-frame history on frame 0
    assert doc.can_undo_dataset is False

    # append_images deduplicates
    added, skipped = doc.append_images([p1, p2], description="add")
    assert (added, skipped) == (1, 1)
    assert len(doc.image_files) == 3
    assert doc.can_undo_dataset is True

    # append_dataset merges classes & remaps IDs & preserves split_map
    stats = doc.append_dataset(
        [p2, p3],
        {
            0: [Annotation(id=99, class_id=0, confidence=0.7, bbox=(0.1, 0.1, 0.1, 0.1))],
            1: [
                Annotation(id=100, class_id=0, confidence=0.9, bbox=(0.4, 0.4, 0.2, 0.2)),
                Annotation(id=101, class_id=1, confidence=0.85, bbox=(0.6, 0.6, 0.1, 0.1)),
            ],
        },
        {0: "CAR", 1: "person"},
        {1: "test"},
        description="append",
    )
    assert stats == {
        "added_images": 1,
        "skipped_images": 1,
        "added_annotations": 2,
        "added_classes": 1,
    }
    assert doc.class_names == {0: "car", 1: "person"}
    assert doc.split_map[3] == "test"
    assert [a.class_id for a in doc.frame_annotations[3]] == [0, 1]
    assert len({a.id for anns in doc.frame_annotations.values() for a in anns}) == 5

    # remove_images re-indexes annotations, split_map, and per-frame histories
    removed = doc.remove_images([0], description="delete")
    assert removed == 1
    assert doc.image_files == [p1, p2, p3]
    assert doc.split_map == {0: "val", 2: "test"}
    assert len(doc.frame_annotations[0]) == 1
    assert doc._histories.get(0, []) == []
    assert doc._current_frame_index == 0

    # Undo delete -> restores p0, its history, and split_map
    assert doc.undo_dataset_change() == "delete"
    assert doc.image_files == [p0, p1, p2, p3]
    assert doc.split_map == {0: "train", 1: "val", 3: "test"}
    assert len(doc.frame_annotations[0]) == 2
    assert len(doc._histories.get(0, [])) == 1

    # Undo append -> restores 3 images and 1 class
    assert doc.undo_dataset_change() == "append"
    assert doc.image_files == [p0, p1, p2]
    assert doc.class_names == {0: "car"}

    # Undo add -> restores original 2 images, stack empty
    assert doc.undo_dataset_change() == "add"
    assert doc.image_files == [p0, p1]
    assert doc.can_undo_dataset is False


def test_main_window_explorer_delete_and_undo_flow(qtbot, monkeypatch, tmp_path: Path):
    monkeypatch.setattr(ModelController, "load_grounding_dino", lambda self, root: False)
    orig_shared = MainWindow._shared_model_ctrl
    MainWindow._shared_model_ctrl = ModelController()
    try:
        win = MainWindow()
        qtbot.addWidget(win)
        files = [_save_dummy_image(tmp_path / f"img_{i}.png") for i in range(3)]
        win.project.replace_data(
            image_files=files,
            frame_annotations={
                0: [Annotation(id=1, class_id=0, confidence=0.9, bbox=(0.5, 0.5, 0.2, 0.2))],
            },
            class_names={0: "person"},
            split_map={0: "train", 1: "val", 2: "test"},
            current_frame_index=0,
        )
        win._sync_ui_after_dataset_mutation(0)
        assert win.explorer.file_list.count() == 3
        assert win.state_manager.state.total_frames == 3
        assert win.explorer.undo_dataset_btn.isEnabled() is False

        # Delete 1 image
        win._on_explorer_delete_images([1])
        assert win.explorer.file_list.count() == 2
        assert win.state_manager.state.total_frames == 2
        assert win.explorer.undo_dataset_btn.isEnabled() is True

        # Delete remaining 2 images -> empty canvas state
        win._on_explorer_delete_images([0, 1])
        assert win.explorer.file_list.count() == 0
        assert win.state_manager.state.total_frames == 0
        assert win.canvas._image is None

        # Undo twice -> all 3 images and frame 0 annotation restored
        win.explorer.undo_dataset_btn.click()
        assert win.explorer.file_list.count() == 2
        win.explorer.undo_dataset_btn.click()
        assert win.explorer.file_list.count() == 3
        assert win.state_manager.state.total_frames == 3
        assert len(win.project.frame_annotations[0]) == 1
        assert win.explorer.undo_dataset_btn.isEnabled() is False
        win.project.is_modified = False
    finally:
        MainWindow._shared_model_ctrl = orig_shared


# ---------------------------------------------------------------------------
# 3. Prominent SAM3/model weight loading & button lock
# ---------------------------------------------------------------------------


class _FakeAsyncSam(QObject):
    loading_progress = Signal(str)
    loading_finished = Signal(bool)

    def __init__(self):
        super().__init__()
        self._loaded = False
        self.load_calls = 0

    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self.load_calls += 1

    def unload(self) -> None:
        self._loaded = False
        self.loading_finished.emit(False)

    def get_last_error(self):
        return None


def test_model_load_banner_multi_model_lifecycle(qtbot):
    set_language(LANG_ZH, persist=False)
    banner = ModelLoadBanner()
    qtbot.addWidget(banner)
    assert banner.isHidden() is True

    banner.start_loading("sam3")
    assert banner.isHidden() is False
    assert banner.is_active() is True
    assert "SAM3" in banner.message_label.text()

    banner.update_message("sam3", "加载 SAM3 权重中...")
    assert "加载 SAM3 权重中..." in banner.message_label.text()

    banner.start_loading("grounding_dino")
    banner.finish_loading("sam3")
    # Still visible because grounding_dino is still loading
    assert banner.isHidden() is False
    assert "GroundingDINO" in banner.message_label.text()

    banner.finish_loading("grounding_dino")
    assert banner.isHidden() is True
    assert banner.is_active() is False
    set_language(LANG_EN, persist=False)


def test_model_controller_locks_duplicate_sam3_load_and_emits_signals():
    ctrl = ModelController()
    fake_sam = _FakeAsyncSam()
    ctrl.set_sam_model(fake_sam)

    states = []
    progress_msgs = []
    ctrl.loading_state_changed.connect(lambda k, b: states.append((k, b)))
    ctrl.loading_progress_changed.connect(lambda k, m: progress_msgs.append((k, m)))

    assert ctrl.load_sam3() is True
    assert ctrl.is_sam3_loading() is True
    assert ctrl.is_model_loading("sam3") is True
    assert fake_sam.load_calls == 1

    # Duplicate click while loading must NOT trigger another load()
    assert ctrl.load_sam3() is True
    assert fake_sam.load_calls == 1

    fake_sam.loading_progress.emit("halfway")
    assert progress_msgs == [("sam3", "halfway")]

    fake_sam._loaded = True
    fake_sam.loading_finished.emit(True)
    assert ctrl.is_sam3_loading() is False
    assert ctrl.is_sam3_loaded() is True
    assert states == [("sam3", True), ("sam3", False)]


def test_main_window_and_status_dialog_lock_sam3_button_while_loading(qtbot, monkeypatch):
    monkeypatch.setattr(ModelController, "load_grounding_dino", lambda self, root: False)
    orig_shared = MainWindow._shared_model_ctrl
    ctrl = ModelController()
    fake_sam = _FakeAsyncSam()
    ctrl.set_sam_model(fake_sam)
    MainWindow._shared_model_ctrl = ctrl
    try:
        win = MainWindow()
        qtbot.addWidget(win)
        dlg = ModelStatusDialog(ctrl, on_load_sam=win._load_sam_model, parent=win)
        qtbot.addWidget(dlg)

        assert win._act_load_sam3.isEnabled() is True
        assert dlg._cards["sam3"]["button"].isEnabled() is True
        assert win.model_load_banner.isHidden() is True

        # Start SAM3 load
        win._load_sam_model()
        assert fake_sam.load_calls == 1
        assert win.model_load_banner.isHidden() is False
        assert win.top_bar.model_progress.isHidden() is False
        assert win._act_load_sam3.isEnabled() is False
        assert win._act_unload_sam3.isEnabled() is False
        assert dlg._cards["sam3"]["button"].isEnabled() is False
        assert dlg._cards["sam3"]["progress_bar"].isHidden() is False

        # Duplicate invocation is ignored
        win._load_sam_model()
        assert fake_sam.load_calls == 1

        # Complete successfully -> banner hides, load stays disabled (already loaded), unload enabled
        fake_sam._loaded = True
        fake_sam.loading_finished.emit(True)
        assert win.model_load_banner.isHidden() is True
        assert win.top_bar.model_progress.isHidden() is True
        assert win._act_load_sam3.isEnabled() is False
        assert win._act_unload_sam3.isEnabled() is True
        assert dlg._cards["sam3"]["progress_bar"].isHidden() is True

        # Unload and test failure path -> load unlocks again
        ctrl.unload_sam3()
        assert win._act_load_sam3.isEnabled() is True
        assert dlg._cards["sam3"]["button"].isEnabled() is True
        ctrl.set_sam_model(fake_sam)
        win._load_sam_model()
        assert fake_sam.load_calls == 2
        assert win._act_load_sam3.isEnabled() is False
        fake_sam.loading_finished.emit(False)
        assert win.model_load_banner.isHidden() is True
        assert win._act_load_sam3.isEnabled() is True
        assert dlg._cards["sam3"]["button"].isEnabled() is True
        win.project.is_modified = False
    finally:
        MainWindow._shared_model_ctrl = orig_shared


def test_inspector_sam_commit_bar_stylesheet_is_scoped_and_preserves_button_role(qtbot):
    from src.gui.components.inspector_panel import InspectorPanel

    panel = InspectorPanel()
    qtbot.addWidget(panel)
    panel.set_sam_commit_available(True)
    assert panel._sam_bar.objectName() == "samCommitBar"
    assert "QFrame#samCommitBar" in panel._sam_bar.styleSheet()
    assert panel._sam_commit_btn.property("role") == "accent-jade"


def test_topbar_progress_hidden_after_grounding_load_sequence(qtbot, monkeypatch):
    from src.gui.controllers.model_controller import ModelController
    from src.gui.main_window import MainWindow

    orig_shared = MainWindow._shared_model_ctrl
    try:
        ctrl = ModelController()
        MainWindow._shared_model_ctrl = ctrl
        monkeypatch.setattr(ModelController, "load_grounding_dino", lambda self, root="": False)
        win = MainWindow()
        qtbot.addWidget(win)

        ctrl._grounding_loading = True
        win._on_model_loading("Device: cuda")
        assert win.top_bar.model_progress.isHidden() is False
        assert "GPU" in win.top_bar.device_label.text()

        # Completion hides progress; late/trailing progress signal must not re-show it
        ctrl._grounding_loading = False
        win._on_model_loaded(True)
        win._on_model_loading("Model loaded")
        assert win.top_bar.model_progress.isHidden() is True
        win.project.is_modified = False
    finally:
        MainWindow._shared_model_ctrl = orig_shared
