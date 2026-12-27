# src/gui/main_window.py
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys as _sys
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QIcon, QImage, QKeySequence
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QMainWindow,
    QMenu,
    QMessageBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)


from src.product_config import get_product_config
from src.runtime_paths import get_bundle_root


def _get_project_root() -> Path:
    """获取项目根目录，兼容 PyInstaller 打包（sys._MEIPASS）和源码运行（__file__）。"""
    return get_bundle_root()

from .components.canvas_widget import CanvasWidget, Tool
from .components.detect_panel import DetectPanel
from .components.explorer_panel import ExplorerPanel
from .components.inspector_panel import InspectorPanel
from .components.model_load_progress import ModelLoadBanner
from .components.nav_rail import NavRail
from .components.playback_bar import PlaybackBar
from .components.top_bar import TopBar
from .controllers.annotation_controller import AnnotationController
from .controllers.detect_controller import DetectController
from .controllers.export_controller import ExportController
from .controllers.file_controller import FileController
from .controllers.model_controller import ModelController, get_inference_busy_message
from .controllers.playback_controller import PlaybackController
from .controllers.quick_detect_runner import QuickDetectWorker
from .controllers.sam_click_controller import SamClickController
from .i18n import (
    LANG_EN,
    LANG_ZH,
    get_language,
    language_notifier,
    set_language,
    tr,
)
from .dialogs.about_dialog import AboutDialog
from .dialogs.auto_annotate_dialog import AutoAnnotateDialog
from .dialogs.detect_dialog import DetectDialog
from .dialogs.image_resize_dialog import ImageResizeDialog
from .dialogs.image_split_dialog import ImageSplitDialog
from .dialogs.model_status_dialog import ModelStatusDialog
from .dialogs.process_video_dialog import ProcessVideoDialog
from .dialogs.refine_segmentation_dialog import (
    RefineSegmentationDialog,
    RefineSegmentationWorker,
    _prompt_from_class_names,
)
from .dialogs.replace_class_dialog import ReplaceClassDialog
from .dialogs.shortcuts_dialog import ShortcutsDialog
from .managers.shortcut_manager import ShortcutManager
from .models.app_state import AppStateManager
from .models.detection_state import AppMode
from .models.project_document import Annotation, ProjectDocument
from .styles.theme_tokens import load_archival_stylesheet
from .utils.class_utils import coerce_class_id, display_class_name, normalize_class_name
from .utils.exporters.mask_exporter import MaskExporter
from .utils.importers import COCOImporter, VOCImporter, YOLOImporter
from .utils.replace_frame_warning import (
    POLYGON_REPLACE_NOTE,
    count_frames_with_polygons,
    frames_have_polygons,
    replace_warning_message,
)


class MainWindow(QMainWindow):
    """主应用窗口 - 暖纸档案风一体化工作台"""

    file_loaded = Signal(object)       # Path
    frame_changed = Signal(int)        # frame index
    annotations_changed = Signal(list) # annotations

    _shared_model_ctrl: Optional[ModelController] = None

    def __init__(self):
        super().__init__()
        self._product = get_product_config()
        self._load_stylesheet()
        self.setWindowTitle(self._product.window_title)

        root = _get_project_root()
        for rel in (
            getattr(self._product, "icon_relpath", "assets/visionforge.ico"),
            getattr(self._product, "app_icon_relpath", "src/gui/resources/app_icon.png"),
            self._product.logo_filename,
        ):
            icon_path = root / rel
            if icon_path.exists():
                self.setWindowIcon(QIcon(str(icon_path)))
                break

        self.resize(1440, 900)
        self._explorer_filter = "all"
        self._device = "CPU"
        self._auto_annotation_logs = []
        self._previous_frame = 0
        self._current_image_path = None
        self._quick_detect_worker: Optional[QuickDetectWorker] = None

        self._setup_ui()
        self._setup_shortcuts()
        self._setup_menus()
        self._setup_status_bar()

        # State & Controllers
        self.state_manager = AppStateManager()
        self.project = ProjectDocument()
        self.file_ctrl = FileController(self.project)
        self.ann_ctrl = AnnotationController(self.project, self.state_manager)
        if MainWindow._shared_model_ctrl is None:
            MainWindow._shared_model_ctrl = ModelController()
        self.model_ctrl = MainWindow._shared_model_ctrl
        self.export_ctrl = ExportController(self.project)
        self.playback_ctrl = PlaybackController(self.project, self.state_manager)
        self.detect_ctrl = DetectController()
        self.sam_click_ctrl = SamClickController(
            self.project,
            self.state_manager,
            self.ann_ctrl,
            self.model_ctrl,
            self.canvas,
            parent=self,
            parent_widget=self,
            selected_class_provider=lambda: self.state_manager.state.selected_class_id,
        )

        # Models
        self._init_grounding_model()
        self._init_sam_model()

        # Signals & initial state
        self._connect_signals()
        self._init_classes()
        self._on_tool_changed(self.state_manager._state.selected_tool)
        self._apply_app_mode(AppMode.ANNOTATE)
        self._refresh_top_bar_counts()
        self._refresh_model_summary()

    # ==================== UI Construction ====================

    def _load_stylesheet(self) -> None:
        qss = load_archival_stylesheet(_get_project_root(), self._product.stylesheet_relpath)
        if qss:
            self.setStyleSheet(qss)

    def _setup_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Top 48px unified header
        self.top_bar = TopBar(central)
        self.top_bar.set_mode_switcher_visible(self._product.feature_mode_switcher)
        self._model_load_progress = self.top_bar.model_progress
        root_layout.addWidget(self.top_bar)

        # Prominent model weight loading banner (shown beneath TopBar while loading)
        self.model_load_banner = ModelLoadBanner(central)
        root_layout.addWidget(self.model_load_banner)

        # Main workspace row: NavRail + 3-pane Splitter
        body_wrap = QWidget(central)
        body_layout = QHBoxLayout(body_wrap)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)

        self.nav_rail = NavRail(body_wrap)
        body_layout.addWidget(self.nav_rail)

        self._main_splitter = QSplitter(Qt.Horizontal, body_wrap)
        self._main_splitter.setHandleWidth(1)
        self._main_splitter.setChildrenCollapsible(False)

        # Left explorer (235px)
        self.explorer = ExplorerPanel(self._main_splitter)
        self.explorer_dock = self.explorer
        self._main_splitter.addWidget(self.explorer)

        # Center stack: Canvas + 36px PlaybackBar
        center_container = QWidget(self._main_splitter)
        center_layout = QVBoxLayout(center_container)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)

        self.canvas = CanvasWidget(center_container)
        center_layout.addWidget(self.canvas, stretch=1)

        self.playback_bar = PlaybackBar(center_container)
        self._frame_slider = self.playback_bar.frame_slider
        center_layout.addWidget(self.playback_bar)

        self._main_splitter.addWidget(center_container)

        # Right stack: InspectorPanel / DetectPanel (285px)
        self._right_stack = QStackedWidget(self._main_splitter)
        self._right_stack.setMinimumWidth(255)
        self._right_stack.setMaximumWidth(390)
        self.inspector = InspectorPanel(self._right_stack)
        self.detect_panel = DetectPanel(self._right_stack)
        self._right_stack.addWidget(self.inspector)
        self._right_stack.addWidget(self.detect_panel)
        self.inspector_dock = self._right_stack
        self._main_splitter.addWidget(self._right_stack)

        self._main_splitter.setSizes([235, 905, 300])
        self._main_splitter.setStretchFactor(0, 0)
        self._main_splitter.setStretchFactor(1, 1)
        self._main_splitter.setStretchFactor(2, 0)

        body_layout.addWidget(self._main_splitter, stretch=1)
        root_layout.addWidget(body_wrap, stretch=1)

    def _setup_shortcuts(self) -> None:
        self.shortcut_manager = ShortcutManager(self)

    def _setup_menus(self) -> None:
        """构建 5 组导航轨弹出菜单 + 顶栏导出菜单。"""
        # Hide legacy menu bar visually
        self.menuBar().setVisible(False)
        self._translatable_items: list[tuple[object, str]] = []

        def _reg(obj, key: str):
            self._translatable_items.append((obj, key))
            return obj

        def _menu(key: str, parent=None) -> QMenu:
            m = QMenu(tr(key), parent)
            return _reg(m, key)

        def _act(menu: QMenu, key: str, slot, shortcut=None) -> QAction:
            if shortcut is not None:
                a = menu.addAction(tr(key), slot, shortcut)
            else:
                a = menu.addAction(tr(key), slot)
            return _reg(a, key)

        # ---- Export submenu (shared by File menu and TopBar Export button) ----
        export_menu = _menu("menu.export", self)
        export_menu.setToolTipsVisible(True)

        voc_menu = _menu("menu.export_voc", export_menu)
        _act(voc_menu, "menu.current_frame", lambda: self._export_current_frame("voc"))
        _act(voc_menu, "menu.batch_export", lambda: self._export_batch("voc"))
        export_menu.addMenu(voc_menu)

        coco_menu = _menu("menu.export_coco", export_menu)
        _act(coco_menu, "menu.current_frame", lambda: self._export_current_frame("coco"))
        _act(coco_menu, "menu.batch_export", lambda: self._export_batch("coco"))
        export_menu.addMenu(coco_menu)

        export_menu.addSeparator()

        mask_menu = _menu("menu.export_mask", export_menu)
        _act(mask_menu, "menu.current_frame", self._export_mask_current)
        _act(mask_menu, "menu.batch_export", self._export_mask_batch)
        export_menu.addMenu(mask_menu)

        yolo_menu = _menu("menu.export_yolo", export_menu)
        _act(yolo_menu, "menu.yolo_detect", self._export_yolo_dataset)
        _act(yolo_menu, "menu.yolo_seg", self._export_yolo_seg_dataset)
        _act(yolo_menu, "menu.yolo_pose", lambda: self._export_yolo_task("yolo_pose", "export.yolo_task_pose"))
        _act(yolo_menu, "menu.yolo_obb", lambda: self._export_yolo_task("yolo_obb", "export.yolo_task_obb"))
        export_menu.addMenu(yolo_menu)

        self._export_menu = export_menu
        self.top_bar.set_export_menu(export_menu)

        # ---- File Menu ----
        file_menu = _menu("menu.file", self)
        _act(file_menu, "menu.open_video", self._open_video, QKeySequence.Open)
        _act(file_menu, "menu.open_images", self._open_images, QKeySequence("Ctrl+Shift+O"))
        file_menu.addSeparator()
        _act(file_menu, "menu.save", self._save, QKeySequence.Save)
        _act(file_menu, "menu.open_project", self._open_project, QKeySequence("Ctrl+Shift+P"))
        file_menu.addSeparator()
        file_menu.addMenu(export_menu)

        import_menu = _menu("menu.import_dataset", file_menu)
        _act(import_menu, "menu.import_yolo", self._import_yolo_dataset)
        _act(import_menu, "menu.import_voc", self._import_voc_dataset)
        _act(import_menu, "menu.import_coco", self._import_coco_dataset)
        file_menu.addMenu(import_menu)

        file_menu.addSeparator()
        _act(file_menu, "menu.export_logs", self._export_logs)
        file_menu.addSeparator()
        _act(file_menu, "menu.exit", self.close, QKeySequence.Quit)

        # ---- Edit Menu ----
        edit_menu = _menu("menu.edit", self)
        undo_act = _act(edit_menu, "menu.undo", self._undo, QKeySequence.Undo)
        redo_act = _act(edit_menu, "menu.redo", self._redo, QKeySequence.Redo)
        # Register on MainWindow so Ctrl+Z/Ctrl+Y work without a visible QMenuBar
        self.addAction(undo_act)
        self.addAction(redo_act)
        edit_menu.addSeparator()
        _act(edit_menu, "menu.delete_selected", self._delete_selected, QKeySequence.Delete)
        _act(edit_menu, "menu.replace_class", self._replace_class_labels)
        edit_menu.addSeparator()
        _act(edit_menu, "menu.image_resize", self._open_image_resize)
        _act(edit_menu, "menu.image_split", self._open_image_split)

        # ---- View Menu ----
        view_menu = _menu("menu.view", self)
        _act(view_menu, "menu.toggle_explorer", self._toggle_explorer, QKeySequence("Ctrl+B"))
        _act(view_menu, "menu.toggle_inspector", self._toggle_inspector, QKeySequence("Ctrl+Shift+B"))
        _act(view_menu, "menu.fit_canvas", self.canvas.fit_to_viewport)
        view_menu.addSeparator()

        lang_menu = _menu("menu.language", view_menu)
        self._lang_action_group = QActionGroup(self)
        self._lang_action_group.setExclusive(True)
        self._lang_en_action = _act(lang_menu, "menu.lang_en", lambda: self._on_language_requested(LANG_EN))
        self._lang_en_action.setCheckable(True)
        self._lang_zh_action = _act(lang_menu, "menu.lang_zh", lambda: self._on_language_requested(LANG_ZH))
        self._lang_zh_action.setCheckable(True)
        self._lang_action_group.addAction(self._lang_en_action)
        self._lang_action_group.addAction(self._lang_zh_action)
        view_menu.addMenu(lang_menu)
        self._sync_language_actions(get_language())

        view_menu.addSeparator()
        _act(view_menu, "menu.fullscreen", self._toggle_fullscreen, QKeySequence.FullScreen)

        # ---- Model Menu ----
        model_menu = _menu("menu.model", self)
        _act(model_menu, "menu.auto_annotate", self._auto_annotate)
        if self._product.feature_detect_mode:
            _act(model_menu, "menu.detect_current", self._run_detect)
        _act(model_menu, "menu.process_video", self._process_video)
        _act(model_menu, "menu.refine_current", self._refine_segmentation_current)
        _act(model_menu, "menu.refine_batch", self._refine_segmentation_batch)
        model_menu.addSeparator()
        self._act_load_gdino = _act(model_menu, "menu.load_gdino", self._load_grounding_model)
        self._act_unload_gdino = _act(model_menu, "menu.unload_gdino", self._unload_grounding_model)
        model_menu.addSeparator()
        self._act_load_sam3 = _act(model_menu, "menu.load_sam3", self._load_sam_model)
        self._act_unload_sam3 = _act(model_menu, "menu.unload_sam3", self._unload_sam_model)
        model_menu.addSeparator()
        self._act_load_yolo = _act(model_menu, "menu.load_yolo", self._load_onnx_yolo_model)
        self._act_unload_yolo = _act(model_menu, "menu.unload_yolo", self._unload_onnx_yolo_model)
        model_menu.addSeparator()
        _act(model_menu, "menu.model_status", self._show_model_status)

        # ---- Help Menu ----
        help_menu = _menu("menu.help", self)
        _act(help_menu, "menu.shortcuts", self._show_shortcuts, QKeySequence("Ctrl+?"))
        _act(help_menu, "menu.about", self._show_about)

        self.nav_rail.set_menu("file", file_menu)
        self.nav_rail.set_menu("edit", edit_menu)
        self.nav_rail.set_menu("view", view_menu)
        self.nav_rail.set_menu("model", model_menu)
        self.nav_rail.set_menu("help", help_menu)

        self._sam_commit_action = QAction(tr("action.sam_commit"), self)
        self._sam_commit_action.setToolTip(tr("action.sam_commit_tip"))
        self._sam_commit_action.setEnabled(False)

    def _setup_status_bar(self) -> None:
        self.statusBar().hide()
        self._show_status(tr("common.ready"), 2500)

    def _sync_language_actions(self, lang: str) -> None:
        if hasattr(self, "_lang_en_action"):
            self._lang_en_action.setChecked(lang == LANG_EN)
        if hasattr(self, "_lang_zh_action"):
            self._lang_zh_action.setChecked(lang == LANG_ZH)

    def _on_language_requested(self, lang: str) -> None:
        set_language(lang, persist=True)

    def _on_language_changed(self, lang: str) -> None:
        self.retranslate_ui()
        self._sync_language_actions(lang)
        self.top_bar.set_language(lang)
        self._show_status(tr("status.lang_switched"), 2500)

    def retranslate_ui(self) -> None:
        for obj, key in getattr(self, "_translatable_items", []):
            if isinstance(obj, QMenu):
                obj.setTitle(tr(key))
            else:
                obj.setText(tr(key))
        self._sam_commit_action.setText(tr("action.sam_commit"))
        self._sam_commit_action.setToolTip(tr("action.sam_commit_tip"))
        self.top_bar.retranslate_ui()
        self.model_load_banner.retranslate_ui()
        self.nav_rail.retranslate_ui()
        self.explorer.retranslate_ui()
        self.inspector.retranslate_ui()
        self.detect_panel.retranslate_ui()
        self.playback_bar.retranslate_ui()
        self.canvas.retranslate_ui()
        self._sync_model_action_states()
        self._refresh_model_summary()
        self._refresh_top_bar_counts()
        self._update_inspector()
        self._on_project_dirty_changed(self.project.is_modified)

    def _show_status(self, message: str, timeout_ms: int = 3000) -> None:
        self.playback_bar.show_status(message, timeout_ms)

    def _show_model_load_progress(self) -> None:
        bar = getattr(self, "_model_load_progress", None)
        if bar is not None:
            bar.setVisible(True)

    def _hide_model_load_progress(self) -> None:
        bar = getattr(self, "_model_load_progress", None)
        if bar is not None:
            bar.setVisible(False)

    # ==================== Signals & Initialization ====================

    def _init_classes(self) -> None:
        default_classes = {
            0: "person",
            1: "car",
            2: "bicycle",
            3: "dog",
            4: "cat",
        }
        self.project.class_names = default_classes.copy()
        self.explorer.set_classes(default_classes)
        self.inspector.set_class_names(default_classes)
        self.explorer.set_selected_class(0)

    def _connect_signals(self) -> None:
        # TopBar
        self.top_bar.save_requested.connect(self._save)
        self.top_bar.undo_requested.connect(self._undo)
        self.top_bar.redo_requested.connect(self._redo)
        self.top_bar.filter_changed.connect(self._on_filter_changed)
        self.top_bar.mode_changed.connect(
            lambda m: self._set_app_mode(AppMode.DETECT if m == "detect" else AppMode.ANNOTATE)
        )
        self.top_bar.language_changed.connect(self._on_language_requested)
        language_notifier().language_changed.connect(self._on_language_changed)

        # PlaybackBar
        self.playback_bar.first_requested.connect(self._first_frame)
        self.playback_bar.prev_requested.connect(self._prev_frame)
        self.playback_bar.play_toggled.connect(self._toggle_playback)
        self.playback_bar.next_requested.connect(self._next_frame)
        self.playback_bar.last_requested.connect(self._last_frame)
        self.playback_bar.slider_changed.connect(self._on_slider_changed)
        self.playback_bar.zoom_out_requested.connect(lambda: self._set_zoom(self.canvas._zoom * 0.9))
        self.playback_bar.zoom_in_requested.connect(lambda: self._set_zoom(self.canvas._zoom * 1.1))
        self.playback_bar.zoom_reset_requested.connect(lambda: self._set_zoom(1.0))

        # Canvas
        self.canvas.zoom_changed.connect(self._on_zoom_changed)
        self.canvas.annotation_created.connect(self._on_annotation_created)
        self.canvas.annotation_modified.connect(self._on_annotation_modified)
        self.canvas.annotation_deleted.connect(self._on_annotation_deleted)
        self.canvas.annotation_selected.connect(self._on_annotation_selected)
        self.canvas.polygon_created.connect(self._on_polygon_created)
        self.canvas.polygon_edited.connect(self.ann_ctrl.edit_polygon)
        self.canvas.sam_click_at.connect(self.sam_click_ctrl.handle_click)
        self.canvas.sam_confirm_requested.connect(self.sam_click_ctrl.commit)
        self.canvas.annotation_selected.connect(self.sam_click_ctrl.note_annotation_selected)
        self.canvas.import_requested.connect(self._on_empty_import_clicked)
        self.canvas.paths_dropped.connect(self._on_paths_dropped)
        self.canvas.class_required_for_tool.connect(self._on_canvas_class_required)
        self.canvas.floating_ai_bar.run_requested.connect(self._on_floating_ai_run)

        self.canvas.set_callbacks(
            get_annotations=lambda: self.project.visible_annotations,
            get_class_names=lambda: self.project.class_names,
        )

        # State manager
        self.state_manager.frame_changed.connect(self._on_frame_changed)
        self.state_manager.tool_changed.connect(self._on_tool_changed)
        self.state_manager.tool_changed.connect(self.sam_click_ctrl.on_tool_changed)
        self.state_manager.frame_changed.connect(self.sam_click_ctrl.on_frame_changed)
        self.state_manager.file_changed.connect(
            lambda _path: self.sam_click_ctrl.discard_session()
        )
        self.state_manager.playback_changed.connect(self.playback_bar.set_playing)

        # Explorer
        self.explorer.frame_selected.connect(self.state_manager.set_frame)
        self.explorer.tool_selected.connect(self._on_tool_selected)
        self.explorer.class_selected.connect(self._on_class_selected)
        self.explorer.class_added.connect(self._on_class_added)
        self.explorer.class_renamed.connect(self._on_class_renamed)
        self.explorer.class_deleted.connect(self._on_class_deleted)
        self.explorer.dataset_add_requested.connect(self._on_explorer_add_dataset)
        self.explorer.dataset_delete_requested.connect(self._on_explorer_delete_images)
        self.explorer.dataset_undo_requested.connect(self._on_explorer_undo_dataset)

        # Inspector
        self.inspector.tool_selected.connect(self._on_tool_selected)
        self.inspector.format_tool_info_requested.connect(self._on_format_tool_info)
        self.inspector.visibility_toggled.connect(self._on_annotation_visibility_toggled)
        self.inspector.sam_commit_requested.connect(self.sam_click_ctrl.commit)
        self.inspector.annotation_selected.connect(self._on_inspector_selection)
        self.inspector.annotation_deleted.connect(self._on_annotation_deleted)
        self.inspector.class_changed.connect(self._on_class_changed)
        self.inspector.select_all_requested.connect(self._on_select_all_annotations)
        self.inspector.invert_selection_requested.connect(self._on_invert_selection)
        self.inspector.batch_delete_requested.connect(self._on_batch_delete)
        self.inspector.multi_selection_changed.connect(self._on_multi_selection_changed)

        # SAM Click
        self.detect_ctrl.state.mode_changed.connect(self.sam_click_ctrl.on_mode_changed)
        self.project.data_cleared.connect(self.sam_click_ctrl.discard_session)
        self._sam_commit_action.triggered.connect(self.sam_click_ctrl.commit)
        self.sam_click_ctrl.commit_available.connect(self._sam_commit_action.setEnabled)
        self.sam_click_ctrl.commit_available.connect(self.inspector.set_sam_commit_available)
        self.sam_click_ctrl.status_message.connect(
            lambda msg: self._show_status(msg, 0)
        )

        # ProjectDocument
        self.project.dirty_changed.connect(self._on_project_dirty_changed)
        self.project.current_annotations_changed.connect(self._on_annotations_changed)
        self.project.history_changed.connect(self._on_history_changed)
        self.project.dataset_undo_changed.connect(self.explorer.set_dataset_undo_enabled)
        self.project.selection_changed.connect(self.canvas.set_selected_ids)

        # ModelController live loading state
        self.model_ctrl.loading_state_changed.connect(self._on_ctrl_loading_state_changed)
        self.model_ctrl.loading_progress_changed.connect(self._on_ctrl_loading_progress_changed)
        self.model_ctrl.model_status_changed.connect(self._on_ctrl_model_status_changed)
        for key in self.model_ctrl.get_loading_models():
            self.model_load_banner.start_loading(key)
        self._sync_model_action_states()

        # Detect mode
        self.detect_panel.run_detect_requested.connect(self._run_detect)
        self.detect_panel.clear_requested.connect(self._clear_detect_preview)
        self.detect_panel.export_json_requested.connect(self._export_detect_json)
        self.detect_panel.export_csv_requested.connect(self._export_detect_csv)
        self.detect_panel.export_overlay_requested.connect(self._export_detect_overlay)
        self.detect_panel.convert_to_annotations_requested.connect(
            self._convert_detect_to_annotations
        )
        self.detect_panel.score_filter_changed.connect(
            lambda v: self.detect_ctrl.state.set_score_filter(v)
        )
        self.detect_ctrl.state.detections_changed.connect(self._refresh_detect_overlays)
        self.detect_ctrl.state.score_filter_changed.connect(self._on_detect_score_filter)
        self.detect_ctrl.state.mode_changed.connect(self._on_app_mode_changed)

    # ==================== Model Lifecycle ====================

    def _init_grounding_model(self) -> None:
        model = self.model_ctrl.get_grounding_model()
        if model is not None and model.is_loaded():
            self._on_model_loaded(True)
        elif model is None:
            self._show_model_load_progress()
            self.model_ctrl.load_grounding_dino(str(_get_project_root()))
            model = self.model_ctrl.get_grounding_model()
            if model and model.is_loaded():
                self._on_model_loaded(True)
            elif model:
                model.loading_progress.connect(self._on_model_loading)
                model.loading_finished.connect(self._on_model_loaded)
                self._show_model_load_progress()
            else:
                self._hide_model_load_progress()
        else:
            model.loading_progress.connect(self._on_model_loading)
            model.loading_finished.connect(self._on_model_loaded)
            self._show_model_load_progress()

    def _init_sam_model(self) -> None:
        pass

    def _on_model_loading(self, message: str) -> None:
        if self.model_ctrl.is_any_model_loading():
            self._show_model_load_progress()
        for token in ("Device:", "使用设备:"):
            if token in message:
                device = message.split(token)[-1].strip()
                self._device = device.upper()
                self.top_bar.set_device(device)
                break
        if self.model_ctrl.is_any_model_loading():
            self._show_status(tr("status.model_loading", message=message), 0)

    def _on_model_loaded(self, success: bool) -> None:
        self._hide_model_load_progress()
        self._sync_model_action_states()
        self._refresh_model_summary()
        if success:
            self._show_status(tr("status.model_loaded"), 3000)
        else:
            self._show_status(tr("status.model_load_failed"), 5000)

    def _on_ctrl_loading_state_changed(self, model_key: str, is_loading: bool) -> None:
        if is_loading:
            self.model_load_banner.start_loading(model_key)
        else:
            self.model_load_banner.finish_loading(model_key)
        self._sync_model_action_states()
        self._refresh_model_summary()

    def _on_ctrl_loading_progress_changed(self, model_key: str, message: str) -> None:
        self.model_load_banner.update_message(model_key, message)
        for token in ("Device:", "使用设备:"):
            if token in message:
                device = message.split(token)[-1].strip()
                self._device = device.upper()
                self.top_bar.set_device(device)
                break
        self._show_status(tr("status.model_loading", message=message), 0)

    def _on_ctrl_model_status_changed(self) -> None:
        self._sync_model_action_states()
        self._refresh_model_summary()

    def _sync_model_action_states(self) -> None:
        if not hasattr(self, "model_ctrl") or not hasattr(self, "_act_load_sam3"):
            return
        sam_loading = self.model_ctrl.is_sam3_loading()
        sam_loaded = self.model_ctrl.is_sam3_loaded()
        gdino_loading = self.model_ctrl.is_grounding_loading()
        gdino_loaded = self.model_ctrl.is_grounding_loaded()
        yolo_loading = self.model_ctrl.is_onnx_yolo_loading()
        yolo_loaded = self.model_ctrl.is_onnx_yolo_loaded()
        det_loading = gdino_loading or yolo_loading

        if sam_loading:
            self._act_load_sam3.setEnabled(False)
            self._act_load_sam3.setText(tr("menu.loading_sam3"))
            self._act_unload_sam3.setEnabled(False)
        elif sam_loaded:
            self._act_load_sam3.setEnabled(False)
            self._act_load_sam3.setText(tr("menu.loaded_sam3"))
            self._act_unload_sam3.setEnabled(True)
        else:
            self._act_load_sam3.setEnabled(True)
            self._act_load_sam3.setText(tr("menu.load_sam3"))
            self._act_unload_sam3.setEnabled(False)

        if gdino_loading:
            self._act_load_gdino.setEnabled(False)
            self._act_load_gdino.setText(tr("menu.loading_gdino"))
            self._act_unload_gdino.setEnabled(False)
        elif gdino_loaded:
            self._act_load_gdino.setEnabled(False)
            self._act_load_gdino.setText(tr("menu.loaded_gdino"))
            self._act_unload_gdino.setEnabled(not det_loading)
        else:
            self._act_load_gdino.setEnabled(not det_loading)
            self._act_load_gdino.setText(tr("menu.load_gdino"))
            self._act_unload_gdino.setEnabled(False)

        if yolo_loading:
            self._act_load_yolo.setEnabled(False)
            self._act_load_yolo.setText(tr("menu.loading_yolo"))
            self._act_unload_yolo.setEnabled(False)
        else:
            self._act_load_yolo.setEnabled(not det_loading)
            self._act_load_yolo.setText(tr("menu.load_yolo"))
            self._act_unload_yolo.setEnabled(yolo_loaded and not det_loading)

    def _refresh_model_summary(self) -> None:
        if not hasattr(self, "model_ctrl"):
            return
        status = self.model_ctrl.get_model_status()
        active = self.model_ctrl.get_active_detector()
        if self.model_ctrl.is_onnx_yolo_loading():
            det_name = tr("topbar.yolo_loading")
            self.canvas.floating_ai_bar.set_closed_set_mode(False)
        elif self.model_ctrl.is_grounding_loading():
            det_name = tr("topbar.gdino_loading")
            self.canvas.floating_ai_bar.set_closed_set_mode(False)
        elif active == "onnx_yolo" or status.get("onnx_yolo"):
            det_name = tr("topbar.model_custom_yolo")
            self.canvas.floating_ai_bar.set_closed_set_mode(True)
        elif status.get("grounding_dino"):
            det_name = tr("topbar.model_grounding_dino")
            self.canvas.floating_ai_bar.set_closed_set_mode(False)
        else:
            det_name = tr("topbar.model_no_detector")
            self.canvas.floating_ai_bar.set_closed_set_mode(False)

        if self.model_ctrl.is_sam3_loading():
            sam_part = tr("topbar.sam3_loading")
        elif status.get("sam3"):
            sam_part = "SAM3 ✓"
        else:
            sam_part = "SAM3"
        self.top_bar.set_model_summary(f"{det_name} · {sam_part}")
        self.top_bar.set_model_loading_active(self.model_ctrl.is_any_model_loading())

    # ==================== Filter & Explorer Sync ====================

    def _merged_annotations_map(self) -> dict:
        merged = dict(self.project.frame_annotations)
        cur = self.state_manager._state.current_frame
        if self.project.image_files and 0 <= cur < len(self.project.image_files):
            merged[cur] = list(self.project.current_annotations)
        return merged

    def _refresh_top_bar_counts(self) -> None:
        files = self.project.image_files or []
        total = len(files)
        if total == 0:
            self.top_bar.set_filter_counts(0, 0, 0)
            return
        merged = self._merged_annotations_map()
        unannotated = 0
        low_conf = 0
        for idx in range(total):
            anns = merged.get(idx, [])
            if not anns:
                unannotated += 1
            elif any(
                float(
                    a.get("confidence", 1.0)
                    if isinstance(a, dict)
                    else getattr(a, "confidence", 1.0)
                )
                < 0.5
                for a in anns
            ):
                low_conf += 1
        self.top_bar.set_filter_counts(total, unannotated, low_conf)

    def _refresh_explorer_list(self) -> None:
        self.explorer.set_files(
            self.project.image_files or [],
            split_map=self.project.split_map,
            frame_annotations=self._merged_annotations_map(),
            filter_mode=self._explorer_filter,
        )
        self.explorer.set_current_frame(self.state_manager._state.current_frame)

    def _on_filter_changed(self, filter_mode: str) -> None:
        self._explorer_filter = filter_mode
        self._refresh_explorer_list()

    # ==================== Empty State Import & Drag-Drop ====================

    def _on_empty_import_clicked(self) -> None:
        menu = QMenu(self)
        menu.addAction(tr("menu.open_images"), self._open_images)
        menu.addAction(tr("menu.open_video"), self._open_video)
        menu.addAction(tr("menu.open_project_gsproj"), self._open_project)
        menu.addSeparator()
        menu.addAction(tr("menu.import_yolo_ellipsis"), self._import_yolo_dataset)
        menu.addAction(tr("menu.import_voc_ellipsis"), self._import_voc_dataset)
        menu.addAction(tr("menu.import_coco_ellipsis"), self._import_coco_dataset)
        pos = self.canvas.import_btn.mapToGlobal(self.canvas.import_btn.rect().bottomLeft())
        menu.exec(pos)

    def _on_paths_dropped(self, kind: str, items: list) -> None:
        if not items or not self._confirm_project_replacement():
            return
        if kind == "project":
            if self.file_ctrl.open_project_path(items[0], parent_widget=self):
                self._apply_loaded_project()
        elif kind == "video":
            meta = self.file_ctrl.open_video_path(items[0], parent_widget=self)
            if meta is not None:
                self._apply_opened_video(meta)
        elif kind == "directory":
            meta = self.file_ctrl.open_image_dir_path(items[0], parent_widget=self)
            if meta is not None:
                self._apply_opened_images(meta)
        elif kind == "images":
            meta = self.file_ctrl.open_image_files(items)
            if meta is not None:
                self._apply_opened_images(meta)

    # ==================== Floating AI Bar Inference ====================

    def _on_floating_ai_run(self, prompt: str, confidence: float, use_sam3: bool) -> None:
        if self.canvas._image is None:
            return
        detector = self.model_ctrl.get_loaded_detector()
        if detector is None:
            QMessageBox.warning(
                self, tr("msg.no_detector_title"), tr("msg.no_detector_body")
            )
            return
        if self.model_ctrl.is_inference_busy:
            QMessageBox.warning(
                self, tr("msg.inference_busy_title"), get_inference_busy_message()
            )
            return

        is_closed_set = hasattr(detector, "class_names_list")
        if not is_closed_set and not prompt.strip():
            QMessageBox.warning(self, tr("common.tip"), tr("msg.prompt_required_body"))
            return

        sam_model = None
        if use_sam3:
            if self.model_ctrl.ensure_sam3_loaded(self):
                sam_model = self.model_ctrl.get_sam_model()
                self._refresh_model_summary()
            else:
                self._show_status(tr("status.sam_not_loaded_bbox_only"), 4000)
                use_sam3 = False

        self.canvas.floating_ai_bar.set_busy(True)
        expected_frame = self.state_manager._state.current_frame
        self._quick_detect_worker = QuickDetectWorker(
            image=self.canvas._image,
            frame_index=expected_frame,
            prompt=prompt,
            box_threshold=confidence,
            text_threshold=confidence,
            nms_threshold=0.5,
            detector_model=detector,
            model_ctrl=self.model_ctrl,
            use_sam3=use_sam3,
            sam_model=sam_model,
            project_class_names=self.project.class_names,
            parent=self,
        )
        self._quick_detect_worker.progress.connect(lambda msg: self._show_status(msg, 0))
        self._quick_detect_worker.finished_ok.connect(self._on_floating_ai_finished)
        self._quick_detect_worker.failed.connect(self._on_floating_ai_failed)
        self._quick_detect_worker.start()

    def _on_floating_ai_finished(self, results: list, expected_frame: int) -> None:
        self.canvas.floating_ai_bar.set_busy(False)
        current_frame = self.state_manager._state.current_frame
        if current_frame != expected_frame:
            self._show_status(tr("status.frame_switched_discard"), 4000)
            return

        if self.detect_ctrl.state.mode is AppMode.DETECT:
            w, h = self.canvas._image.width(), self.canvas._image.height()
            source = str(self._current_image_path or self.state_manager.state.current_file or "")
            conf = self.canvas.floating_ai_bar.get_confidence()
            self.detect_ctrl.store_results(
                frame_key=self._detect_frame_key(),
                results=results,
                prompt=self.canvas.floating_ai_bar.get_prompt(),
                box_threshold=conf,
                text_threshold=conf,
                image_width=w,
                image_height=h,
                source_path=source,
            )
            self._refresh_detect_overlays()
            self._show_status(tr("status.detect_preview_count", count=len(results)), 4000)
            return

        if not results:
            self._show_status(tr("status.no_targets_detected"), 3000)
            return

        added, skipped = self._add_auto_annotations(results)
        self._save_frame_annotations(current_frame)
        self._update_inspector()
        self._refresh_explorer_list()
        self._refresh_top_bar_counts()
        self.canvas.update()
        msg = (
            tr("status.detected_added_skipped", added=added, skipped=skipped)
            if skipped
            else tr("status.detected_added", added=added)
        )
        self._show_status(msg, 4000)

    def _on_floating_ai_failed(self, err: str) -> None:
        self.canvas.floating_ai_bar.set_busy(False)
        QMessageBox.critical(self, tr("msg.detect_failed_title"), err)
        self._show_status(tr("status.single_detect_failed"), 4000)

    def _on_explorer_add_dataset(self) -> None:
        if self.project.video_capture is not None:
            QMessageBox.information(
                self, tr("common.tip"), tr("explorer.video_mode_unsupported")
            )
            return
        menu = QMenu(self)
        menu.addAction(tr("explorer.menu_add_images"), self._append_image_files)
        menu.addAction(tr("explorer.menu_add_folder"), self._append_image_dir)
        menu.addSeparator()
        menu.addAction(tr("explorer.menu_append_yolo"), self._append_yolo_dataset)
        menu.addAction(tr("explorer.menu_append_voc"), self._append_voc_dataset)
        menu.addAction(tr("explorer.menu_append_coco"), self._append_coco_dataset)
        pos = self.explorer.add_dataset_btn.mapToGlobal(
            self.explorer.add_dataset_btn.rect().bottomLeft()
        )
        menu.exec(pos)

    def _append_image_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            tr("explorer.menu_add_images"),
            "",
            tr("common.images_filter"),
        )
        if not paths:
            return
        self._append_image_paths([Path(p) for p in paths])

    def _append_image_dir(self) -> None:
        dir_path = QFileDialog.getExistingDirectory(
            self,
            tr("file.select_image_dir"),
            "",
            QFileDialog.ShowDirsOnly | QFileDialog.DontResolveSymlinks,
        )
        if not dir_path:
            return
        directory = Path(dir_path)
        files = sorted(
            entry
            for entry in directory.iterdir()
            if entry.is_file() and entry.suffix.lower() in self.file_ctrl.IMAGE_EXTENSIONS
        )
        if not files:
            QMessageBox.warning(
                self,
                tr("file.no_images_title"),
                tr("file.no_images_body", name=directory.name),
            )
            return
        self._append_image_paths(files)

    def _append_image_paths(self, paths: list[Path]) -> None:
        if not paths:
            return
        was_empty = not self.project.image_files
        if not was_empty:
            self._save_frame_annotations(self.state_manager._state.current_frame)
            self.project._current_frame_index = self.state_manager._state.current_frame
        added, skipped = self.project.append_images(
            paths, description=tr("explorer.undo_desc_add_images", count=len(paths))
        )
        if added == 0:
            self._show_status(tr("status.dataset_add_all_duplicates", skipped=skipped), 4000)
            return
        target_frame = 0 if was_empty else self.state_manager._state.current_frame
        self._sync_ui_after_dataset_mutation(target_frame)
        msg = (
            tr("status.dataset_added_images_skipped", added=added, skipped=skipped)
            if skipped
            else tr("status.dataset_added_images", added=added)
        )
        self._show_status(msg, 4000)

    def _append_yolo_dataset(self) -> None:
        root_dir = QFileDialog.getExistingDirectory(self, tr("msg.select_yolo_root"), "")
        if not root_dir:
            return
        root = Path(root_dir)
        image_path = root / "images"
        label_path = root / "labels"
        if not image_path.is_dir() or not label_path.is_dir():
            QMessageBox.warning(self, tr("msg.invalid_dir_title"), tr("msg.invalid_yolo_dir"))
            return
        task = self.file_ctrl.prompt_yolo_import_task(self)
        if not task:
            return
        importer = YOLOImporter()
        try:
            image_files, frame_annotations, class_names, split_map, result = (
                importer.import_dataset(image_path, label_path, task_choice=task)
            )
            if result.needs_task_choice:
                QMessageBox.information(self, tr("msg.need_format_title"), tr("msg.need_format_body"))
                task = self.file_ctrl.prompt_yolo_import_task(self, required=True)
                if not task:
                    return
                image_files, frame_annotations, class_names, split_map, result = (
                    importer.import_dataset(image_path, label_path, task_choice=task)
                )
            self._apply_appended_dataset(
                image_files, frame_annotations, class_names, split_map, result
            )
        except Exception as e:
            QMessageBox.critical(
                self, tr("msg.import_failed_title"), tr("msg.import_failed_body", err=str(e))
            )

    def _append_voc_dataset(self) -> None:
        root_dir = QFileDialog.getExistingDirectory(self, tr("msg.select_voc_root"), "")
        if not root_dir:
            return
        root = Path(root_dir)
        image_dir = root / "JPEGImages"
        label_dir = root / "Annotations"
        if not image_dir.is_dir() or not label_dir.is_dir():
            QMessageBox.warning(self, tr("msg.invalid_dir_title"), tr("msg.invalid_voc_dir"))
            return
        importer = VOCImporter()
        try:
            image_files, frame_annotations, class_names, split_map, result = (
                importer.import_dataset(image_dir, label_dir)
            )
            self._apply_appended_dataset(
                image_files, frame_annotations, class_names, split_map, result
            )
        except Exception as e:
            QMessageBox.critical(
                self, tr("msg.import_failed_title"), tr("msg.import_failed_body", err=str(e))
            )

    def _append_coco_dataset(self) -> None:
        root_dir = QFileDialog.getExistingDirectory(self, tr("msg.select_coco_root"), "")
        if not root_dir:
            return
        root = Path(root_dir)
        image_dir = root / "images"
        label_dir = root / "annotations"
        if not image_dir.is_dir() or not label_dir.is_dir():
            QMessageBox.warning(self, tr("msg.invalid_dir_title"), tr("msg.invalid_coco_dir"))
            return
        importer = COCOImporter()
        try:
            image_files, frame_annotations, class_names, split_map, result = (
                importer.import_dataset(image_dir, label_dir)
            )
            self._apply_appended_dataset(
                image_files, frame_annotations, class_names, split_map, result
            )
        except Exception as e:
            QMessageBox.critical(
                self, tr("msg.import_failed_title"), tr("msg.import_failed_body", err=str(e))
            )

    def _apply_appended_dataset(
        self, image_files, frame_annotations, class_names, split_map, result
    ) -> None:
        was_empty = not self.project.image_files
        if not was_empty:
            self._save_frame_annotations(self.state_manager._state.current_frame)
            self.project._current_frame_index = self.state_manager._state.current_frame
        stats = self.project.append_dataset(
            list(image_files),
            dict(frame_annotations),
            dict(class_names),
            dict(split_map),
            kpt_shape=getattr(result, "kpt_shape", None),
            kpt_names=getattr(result, "kpt_names", None),
            description=tr("explorer.undo_desc_append_dataset", count=len(image_files)),
        )
        if stats["added_images"] == 0:
            self._show_status(
                tr("status.dataset_add_all_duplicates", skipped=stats["skipped_images"]), 4000
            )
            return
        target_frame = 0 if was_empty else self.state_manager._state.current_frame
        self._sync_ui_after_dataset_mutation(target_frame)
        if stats["skipped_images"]:
            msg = tr(
                "status.dataset_appended_summary_skipped",
                images=stats["added_images"],
                anns=stats["added_annotations"],
                classes=stats["added_classes"],
                skipped=stats["skipped_images"],
            )
        else:
            msg = tr(
                "status.dataset_appended_summary",
                images=stats["added_images"],
                anns=stats["added_annotations"],
                classes=stats["added_classes"],
            )
        self._show_status(msg, 4000)

    def _on_explorer_delete_images(self, frame_indices: list[int]) -> None:
        if not frame_indices or self.project.video_capture is not None:
            return
        self._save_frame_annotations(self.state_manager._state.current_frame)
        self.project._current_frame_index = self.state_manager._state.current_frame
        removed = self.project.remove_images(
            frame_indices,
            description=tr("explorer.undo_desc_delete", count=len(frame_indices)),
        )
        if removed > 0:
            self._sync_ui_after_dataset_mutation(self.project._current_frame_index)
            self._show_status(tr("status.dataset_deleted", count=removed), 4000)

    def _on_explorer_undo_dataset(self) -> None:
        desc = self.project.undo_dataset_change()
        if desc is None:
            return
        self._sync_ui_after_dataset_mutation(self.project._current_frame_index)
        self._show_status(tr("status.dataset_undone", action=desc), 4000)

    def _sync_ui_after_dataset_mutation(self, target_frame: Optional[int] = None) -> None:
        self.explorer.set_classes(self.project.class_names)
        self.inspector.set_class_names(self.project.class_names)
        if self.project.class_names:
            cur_cid = self.state_manager.state.selected_class_id
            if cur_cid not in self.project.class_names:
                first_cid = min(self.project.class_names.keys())
                self.explorer.set_selected_class(first_cid)
                self._on_class_selected(first_cid)
        else:
            self.explorer.set_selected_class(None)
            self.state_manager._state.selected_class_id = None
            self.canvas.set_selected_class_id(None)

        self.sam_click_ctrl.discard_session()

        if not self.project.image_files:
            self.state_manager._state.total_frames = 0
            self.state_manager._state.current_frame = 0
            self.state_manager._state.current_file = None
            self._current_image_path = None
            self._previous_frame = 0
            self.canvas.set_image(None)
            self.inspector.clear()
            self._update_split_stats_display()
            self._update_frame_label()
            self._refresh_explorer_list()
            self._refresh_top_bar_counts()
            self._refresh_detect_overlays()
            return

        total = len(self.project.image_files)
        frame = self.project._current_frame_index if target_frame is None else target_frame
        frame = max(0, min(int(frame), total - 1))
        self.state_manager._state.total_frames = total
        self.state_manager._state.current_file = self.project.image_files[0].parent
        self.state_manager._state.current_frame = frame
        self._previous_frame = frame
        self.project._current_frame_index = frame
        self._update_frame_label()
        self._refresh_explorer_list()
        self._load_frame(frame)
        self._refresh_top_bar_counts()
        self._update_inspector()
        self._refresh_detect_overlays()

    # ==================== Dataset Import ====================

    def _import_yolo_dataset(self):
        root_dir = QFileDialog.getExistingDirectory(
            self, tr("msg.select_yolo_root"), ""
        )
        if not root_dir:
            return

        root = Path(root_dir)
        image_path = root / "images"
        label_path = root / "labels"

        if not image_path.is_dir() or not label_path.is_dir():
            QMessageBox.warning(
                self,
                tr("msg.invalid_dir_title"),
                tr("msg.invalid_yolo_dir"),
            )
            return

        task = self.file_ctrl.prompt_yolo_import_task(self)
        if not task:
            return

        importer = YOLOImporter()
        try:
            image_files, frame_annotations, class_names, split_map, result = (
                importer.import_dataset(image_path, label_path, task_choice=task)
            )
            if result.needs_task_choice:
                QMessageBox.information(
                    self,
                    tr("msg.need_format_title"),
                    tr("msg.need_format_body"),
                )
                task = self.file_ctrl.prompt_yolo_import_task(self, required=True)
                if not task:
                    return
                image_files, frame_annotations, class_names, split_map, result = (
                    importer.import_dataset(image_path, label_path, task_choice=task)
                )
            self._show_import_result(
                result, "YOLO", image_files, frame_annotations, class_names, split_map
            )
        except Exception as e:
            QMessageBox.critical(
                self, tr("msg.import_failed_title"), tr("msg.import_failed_body", err=str(e))
            )

    def _import_voc_dataset(self):
        root_dir = QFileDialog.getExistingDirectory(
            self, tr("msg.select_voc_root"), ""
        )
        if not root_dir:
            return

        root = Path(root_dir)
        image_dir = root / "JPEGImages"
        label_dir = root / "Annotations"

        if not image_dir.is_dir() or not label_dir.is_dir():
            QMessageBox.warning(
                self,
                tr("msg.invalid_dir_title"),
                tr("msg.invalid_voc_dir"),
            )
            return

        importer = VOCImporter()
        try:
            image_files, frame_annotations, class_names, split_map, result = (
                importer.import_dataset(image_dir, label_dir)
            )
            self._show_import_result(
                result, "VOC", image_files, frame_annotations, class_names, split_map
            )
        except Exception as e:
            QMessageBox.critical(
                self, tr("msg.import_failed_title"), tr("msg.import_failed_body", err=str(e))
            )

    def _import_coco_dataset(self):
        root_dir = QFileDialog.getExistingDirectory(
            self, tr("msg.select_coco_root"), ""
        )
        if not root_dir:
            return

        root = Path(root_dir)
        image_dir = root / "images"
        label_dir = root / "annotations"

        if not image_dir.is_dir() or not label_dir.is_dir():
            QMessageBox.warning(
                self,
                tr("msg.invalid_dir_title"),
                tr("msg.invalid_coco_dir"),
            )
            return

        importer = COCOImporter()
        try:
            image_files, frame_annotations, class_names, split_map, result = (
                importer.import_dataset(image_dir, label_dir)
            )
            self._show_import_result(
                result, "COCO", image_files, frame_annotations, class_names, split_map
            )
        except Exception as e:
            QMessageBox.critical(
                self, tr("msg.import_failed_title"), tr("msg.import_failed_body", err=str(e))
            )

    def _show_import_result(
        self, result, format_name: str, image_files, frame_annotations, class_names, split_map
    ):
        msg = tr("msg.import_result_header", fmt=format_name, summary=result.summary())
        if result.parse_errors:
            msg += tr("msg.import_warnings_suffix", count=len(result.parse_errors))

        reply = QMessageBox.question(
            self,
            tr("msg.import_result_title"),
            msg + tr("msg.import_open_new_win"),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )

        if reply == QMessageBox.Yes:
            self._open_dataset_in_new_window(
                image_files,
                frame_annotations,
                class_names,
                split_map,
                kpt_shape=getattr(result, "kpt_shape", None),
                kpt_names=getattr(result, "kpt_names", None),
            )
        else:
            self._load_imported_dataset(
                image_files,
                frame_annotations,
                class_names,
                split_map,
                kpt_shape=getattr(result, "kpt_shape", None),
                kpt_names=getattr(result, "kpt_names", None),
            )

    def _open_dataset_in_new_window(
        self,
        image_files,
        frame_annotations,
        class_names,
        split_map,
        kpt_shape=None,
        kpt_names=None,
    ):
        new_window = MainWindow()
        new_window._load_imported_dataset(
            image_files,
            frame_annotations,
            class_names,
            split_map,
            kpt_shape=kpt_shape,
            kpt_names=kpt_names,
        )
        new_window.show()

    def _load_imported_dataset(
        self,
        image_files,
        frame_annotations,
        class_names,
        split_map,
        kpt_shape=None,
        kpt_names=None,
    ):
        if not self._confirm_project_replacement():
            return
        self.project.replace_data(
            image_files=list(image_files),
            frame_annotations=dict(frame_annotations),
            class_names=dict(class_names),
            split_map=dict(split_map),
            current_frame_index=0,
            kpt_shape=kpt_shape,
            kpt_names=kpt_names,
        )
        self.explorer.set_classes(self.project.class_names)
        self.inspector.set_class_names(self.project.class_names)
        if self.project.class_names:
            first_cid = min(self.project.class_names.keys())
            self.explorer.set_selected_class(first_cid)

        if self.project.image_files:
            self.state_manager._state.current_file = self.project.image_files[0].parent
            self.state_manager._state.total_frames = len(self.project.image_files)
            self.state_manager.set_frame(0)
            self._update_frame_label()
            self._load_frame(0)
            self._refresh_explorer_list()
            self._refresh_top_bar_counts()
            self._show_status(
                tr(
                    "status.imported_summary",
                    images=len(self.project.image_files),
                    anns=sum(len(a) for a in self.project.frame_annotations.values()),
                    classes=len(self.project.class_names),
                ),
                4000,
            )

        self._previous_frame = 0

    # ==================== Video / Image Loading ====================

    def _open_video(self):
        if not self._confirm_project_replacement():
            return
        meta = self.file_ctrl.open_video(parent_widget=self)
        if meta is None:
            return
        self._apply_opened_video(meta)

    def _apply_opened_video(self, meta: dict) -> None:
        self.explorer.set_classes({})
        self.inspector.set_class_names({})
        self.explorer.set_selected_class(None)
        self.state_manager._state.selected_class_id = None
        self.canvas.set_selected_class_id(None)
        self.explorer.clear_files()
        path = meta["path"]
        self.state_manager._state.current_file = path
        self.state_manager._state.total_frames = meta["total_frames"]
        self.state_manager._state.fps = meta["fps"]
        self.state_manager.set_frame(0)
        self._previous_frame = 0
        self._update_frame_label()
        self._refresh_top_bar_counts()
        self._show_status(
            tr(
                "status.video_info",
                name=path.name,
                frames=meta["total_frames"],
                fps=meta["fps"],
            ),
            4000,
        )
        self._load_frame(0)

    def _open_images(self):
        if not self._confirm_project_replacement():
            return
        meta = self.file_ctrl.open_image_dir(parent_widget=self)
        if meta is None:
            return
        self._apply_opened_images(meta)

    def _apply_opened_images(self, meta: dict) -> None:
        self.explorer.set_classes({})
        self.inspector.set_class_names({})
        self.explorer.set_selected_class(None)
        self.state_manager._state.selected_class_id = None
        self.canvas.set_selected_class_id(None)
        directory = meta["directory"]
        files = meta["image_files"]
        self.state_manager._state.current_file = directory
        self.state_manager._state.total_frames = len(files)
        self.state_manager.set_frame(0)
        self._previous_frame = 0
        self._refresh_explorer_list()
        self._refresh_top_bar_counts()
        self._update_frame_label()
        self._show_status(
            tr("status.dir_info", name=directory.name, count=len(files)), 4000
        )
        self._load_frame(0)

    # ==================== Frame Loading ====================

    def _load_frame(self, frame_index: int):
        total = self.state_manager._state.total_frames
        if total <= 0:
            return
        frame_index = max(0, min(frame_index, total - 1))

        img = None
        if self.project.video_capture is not None:
            self.project.video_capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ret, frame = self.project.video_capture.read()
            if ret:
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self._current_image_path = self.state_manager._state.current_file
        elif self.project.image_files:
            if 0 <= frame_index < len(self.project.image_files):
                img_path = str(self.project.image_files[frame_index])
                try:
                    img_array = np.fromfile(img_path, dtype=np.uint8)
                    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                    if img is not None:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        self._current_image_path = self.project.image_files[frame_index]
                except Exception:
                    img = cv2.imread(img_path)
                    if img is not None:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        self._current_image_path = self.project.image_files[frame_index]

        if img is not None:
            height, width, _ = img.shape
            bytes_per_line = 3 * width
            img_copy = img.copy()
            qimage = QImage(
                img_copy.data, width, height, bytes_per_line, QImage.Format_RGB888
            ).copy()
            self.canvas.set_image(qimage)
            self.canvas.fit_to_viewport()
            self._load_frame_annotations(frame_index)
            self._update_inspector()
            self.explorer.set_current_frame(frame_index)

    def _load_frame_annotations(self, frame_index: int):
        self.project._current_frame_index = frame_index
        self.project.enable_history(False)
        self.project.current_annotations.clear()
        self.project.clear_selection()

        if frame_index in self.project.frame_annotations:
            for ann_data in self.project.frame_annotations[frame_index]:
                if isinstance(ann_data, dict):
                    ann = Annotation.from_dict(ann_data)
                else:
                    ann = Annotation.from_dict(ann_data.to_dict())
                self.project.current_annotations.append(ann)

        self.project._next_id = max(
            [a.id for a in self.project.current_annotations] + [0]
        ) + 1
        self.project.enable_history(True)
        self.project.current_annotations_changed.emit(self.project.visible_annotations)

    def _save_frame_annotations(self, frame_index: int):
        self.project.frame_annotations[frame_index] = [
            ann.clone() for ann in self.project.current_annotations
        ]

    # ==================== Playback Controls ====================

    def _first_frame(self):
        self.playback_ctrl.first_frame()

    def _prev_frame(self):
        self.playback_ctrl.prev_frame()

    def _next_frame(self):
        self.playback_ctrl.next_frame()

    def _last_frame(self):
        self.playback_ctrl.last_frame()

    def _toggle_playback(self):
        self.playback_ctrl.toggle_playback()
        self.playback_bar.set_playing(self.playback_ctrl.is_playing())

    def _on_slider_changed(self, value: int):
        self.playback_ctrl.go_to_frame(value)

    def _on_frame_changed(self, frame_index: int):
        if self.canvas._tool == Tool.POLYGON:
            self.canvas._cancel_polygon()

        if hasattr(self, "_previous_frame"):
            self._save_frame_annotations(self._previous_frame)

        self._previous_frame = frame_index
        self.project._current_frame_index = frame_index

        self._update_frame_label()
        self._load_frame(frame_index)
        if getattr(self, "detect_ctrl", None) is not None:
            self._refresh_detect_overlays()

    def _update_frame_label(self):
        current = self.state_manager._state.current_frame
        total = self.state_manager._state.total_frames
        self.playback_bar.set_frame_info(current, total)

    def _set_zoom(self, zoom: float):
        self.canvas.set_zoom(zoom)

    def _on_zoom_changed(self, zoom: float):
        self.playback_bar.set_zoom(zoom)

    def ensure_class_for_tool(self, tool: Tool) -> bool:
        """Ensure a class exists and is selected before entering Rectangle/Polygon drawing."""
        if tool not in (Tool.RECTANGLE, Tool.POLYGON):
            return True

        if self.project.class_names:
            cur_id = self.state_manager.state.selected_class_id
            if cur_id not in self.project.class_names:
                first_cid = min(self.project.class_names.keys())
                self.explorer.set_selected_class(first_cid)
                self._on_class_selected(first_cid)
            elif self.canvas._selected_class_id != cur_id:
                self.canvas.set_selected_class_id(cur_id)
            return True

        class_name, ok = QInputDialog.getText(
            self,
            tr("msg.create_class_title"),
            tr("msg.create_class_prompt"),
            text="object",
        )
        name = class_name.strip() if ok and class_name else ""
        if name:
            cid = self.explorer.add_class(name)
            self._on_class_added(name)
            self.explorer.set_selected_class(cid)
            self._on_class_selected(cid)
            return True

        self.state_manager.set_tool(Tool.SELECT)
        self._show_status(tr("status.need_class_before_draw"), 3500)
        return False

    def select_tool_with_guard(self, tool: Tool) -> bool:
        """Activate tool after ensuring required class exists for drawing tools."""
        if not self.ensure_class_for_tool(tool):
            return False
        self.state_manager.set_tool(tool)
        return True

    def _on_canvas_class_required(self, tool_name: str) -> None:
        try:
            tool = Tool(tool_name)
        except ValueError:
            return
        self.ensure_class_for_tool(tool)

    def _on_tool_selected(self, tool_name: str):
        try:
            tool = Tool(tool_name)
        except ValueError:
            return
        self.select_tool_with_guard(tool)

    def _on_format_tool_info(self, key: str) -> None:
        if key == "obb":
            self._show_status(tr("status.obb_info"), 5000)
        elif key == "pose":
            self._show_status(tr("status.pose_info"), 5000)

    def _on_tool_changed(self, tool: Tool):
        self.canvas.set_tool(tool)
        self.explorer.set_selected_tool(tool.value)
        self.inspector.set_selected_tool(tool.value)

        tool_labels = {
            Tool.SELECT: tr("tool.label_select"),
            Tool.RECTANGLE: tr("tool.label_rectangle"),
            Tool.POLYGON: tr("tool.label_polygon"),
            Tool.ERASER: tr("tool.label_eraser"),
            Tool.SAM_CLICK: tr("tool.label_sam_click"),
        }
        self._show_status(
            tr("status.current_tool", tool=tool_labels.get(tool, tool.value)), 2000
        )

    # ==================== Annotation Handlers ====================

    def _on_annotation_created(self, class_id: int, bbox: tuple):
        self.ann_ctrl.add_annotation(class_id, bbox)
        self._save_frame_annotations(self.state_manager._state.current_frame)
        self._update_inspector()
        self._refresh_top_bar_counts()
        self._refresh_explorer_list()

    def _on_polygon_created(self, class_id: int, bbox: tuple, polygon: list):
        ann = self.ann_ctrl.add_annotation(class_id, bbox, polygon=polygon)
        self._save_frame_annotations(self.state_manager._state.current_frame)
        self._update_inspector()
        self._refresh_top_bar_counts()
        self._refresh_explorer_list()
        self._show_status(
            tr("status.polygon_created", id=ann.id, count=len(polygon)), 3000
        )

    def _on_annotation_modified(self, ann_id: int, new_bbox: tuple):
        self.ann_ctrl.modify_annotation(ann_id, new_bbox)
        self._save_frame_annotations(self.state_manager._state.current_frame)
        self._update_inspector()

    def _on_annotation_deleted(self, ann_id: int):
        self.ann_ctrl.delete_annotation(ann_id)
        self._save_frame_annotations(self.state_manager._state.current_frame)
        self._update_inspector()
        self._refresh_top_bar_counts()
        self._refresh_explorer_list()

    def _on_annotation_selected(self, ann_id: int):
        self.ann_ctrl.select_annotation(ann_id)
        self._update_inspector()

    def _on_annotation_visibility_toggled(self, ann_id: int, visible: bool) -> None:
        self.project.update_annotation(ann_id, visible=visible, record_history=False)
        self._save_frame_annotations(self.state_manager._state.current_frame)
        self.canvas.update()
        self._show_status(tr("status.ann_shown") if visible else tr("status.ann_hidden"), 1800)

    def _on_annotations_changed(self, annotations: list):
        _ = annotations
        self.canvas.update()
        self._refresh_top_bar_counts()

    def _on_inspector_selection(self, annotation):
        if annotation:
            self.ann_ctrl.select_annotation(annotation.id)
            self.canvas._hovered_annotation_id = annotation.id
        else:
            self.project.clear_selection()
            self.canvas._hovered_annotation_id = None
        self.canvas.update()

    def _on_class_changed(self, ann_id: int, new_class: int):
        self.ann_ctrl.modify_annotation_class(ann_id, new_class)
        self._save_frame_annotations(self.state_manager._state.current_frame)
        self._update_inspector()
        self.canvas.update()

    def _on_class_selected(self, class_id: int):
        self.canvas.set_selected_class_id(class_id)
        self.state_manager.set_class(class_id)

    def _on_history_changed(self):
        history = self.project.get_history()
        current_index = self.project._history_index
        self.explorer.update_history(history, current_index)

    def _on_class_added(self, name: str):
        classes = self.explorer.get_classes()
        class_id = None
        for cid, cname in classes.items():
            if cname == name:
                class_id = cid
                break
        if class_id is None:
            class_id = len(self.project.class_names)
        self.project.class_names[class_id] = name
        self.ann_ctrl.add_class(name)
        self.inspector.set_class_names(self.project.class_names)
        self._show_status(tr("status.class_added", name=name), 2000)

    def _on_class_renamed(self, class_id: int, new_name: str):
        self.project.class_names[class_id] = new_name
        self.ann_ctrl.rename_class(class_id, new_name)
        self.inspector.set_class_names(self.project.class_names)
        self._update_inspector()
        self.canvas.update()
        self._show_status(tr("status.class_renamed", name=new_name), 2000)

    def _on_class_deleted(self, class_id: int):
        self.ann_ctrl.delete_class(class_id)
        self.inspector.set_class_names(self.project.class_names)
        if not self.project.class_names:
            self.explorer.set_selected_class(None)
            self.state_manager._state.selected_class_id = None
            self.canvas.set_selected_class_id(None)
        elif self.state_manager._state.selected_class_id == class_id:
            next_cid = min(self.project.class_names.keys())
            self.explorer.set_selected_class(next_cid)
            self._on_class_selected(next_cid)
        self._update_inspector()
        self._refresh_top_bar_counts()
        self._refresh_explorer_list()
        self.canvas.update()

    def _ensure_class_registered(self, class_id: int, class_name: str | None = None) -> int:
        if class_id in self.project.class_names:
            return class_id
        name = display_class_name(class_name) or f"Class {class_id}"
        self.project.class_names[class_id] = name
        self.explorer.add_class(name, class_id)
        self.inspector.set_class_names(self.project.class_names)
        return class_id

    def _resolve_annotation_class_id(self, raw_label) -> int | None:
        class_id = coerce_class_id(raw_label)
        if class_id is not None:
            return self._ensure_class_registered(class_id)

        normalized_label = normalize_class_name(raw_label)
        if not normalized_label:
            return None

        for existing_id, existing_name in self.project.class_names.items():
            if normalize_class_name(existing_name) == normalized_label:
                return existing_id

        class_name = display_class_name(raw_label)
        if not class_name:
            return None

        next_id = max(self.project.class_names.keys(), default=-1) + 1
        return self._ensure_class_registered(next_id, class_name)

    def _add_auto_annotations(self, annotations: list) -> tuple[int, int]:
        self.project.enable_history(False)
        added = 0
        skipped = 0
        annotations_data = []

        try:
            for annotation in annotations:
                raw_label = getattr(annotation, "class_name", None)
                bbox = getattr(annotation, "bbox", None)
                confidence = getattr(annotation, "score", None)
                polygon = getattr(annotation, "polygon", None)

                if raw_label is None and isinstance(annotation, tuple) and len(annotation) >= 3:
                    raw_label, bbox, confidence = annotation[:3]
                    polygon = annotation[3] if len(annotation) > 3 else None

                if not isinstance(bbox, tuple) or len(bbox) != 4:
                    skipped += 1
                    continue

                class_id = self._resolve_annotation_class_id(raw_label)
                if class_id is None:
                    skipped += 1
                    continue

                annotations_data.append((class_id, bbox, confidence, polygon))
                added += 1

            if annotations_data:
                self.project.enable_history(True)
                self.ann_ctrl.add_annotations_batch(annotations_data, record_history=True)
        finally:
            self.project.enable_history(True)

        return added, skipped

    # ==================== Selection Handlers ====================

    def _on_select_all_annotations(self):
        all_ids = {ann.id for ann in self.project.visible_annotations}
        self.project.set_selection(all_ids)
        self.canvas.update()
        self._update_inspector()
        self.inspector.clear_detail_view()

    def _on_invert_selection(self):
        all_ids = {ann.id for ann in self.project.visible_annotations}
        selected = self.project.selected_ids
        self.project.set_selection(all_ids - selected)
        self.canvas.update()
        self._update_inspector()
        self.inspector.clear_detail_view()

    def _on_batch_delete(self, ids: set):
        if ids:
            self.project.delete_annotations(ids)
            self._save_frame_annotations(self.state_manager._state.current_frame)
            self._update_inspector()
            self._refresh_top_bar_counts()
            self._refresh_explorer_list()
            self._show_status(tr("status.batch_deleted", count=len(ids)), 2000)

    def _on_multi_selection_changed(self, ids: set):
        self.project.set_selection(ids)
        self.canvas.update()

    def _update_inspector(self):
        current_file = self.state_manager._state.current_file
        file_name = "-"
        split_name = "-"
        current_frame = self.state_manager._state.current_frame
        if current_file:
            file_name = current_file.name
            if self.project.video_capture:
                split_name = "video"
            elif self.project.image_files:
                split_name = self.project.split_map.get(current_frame, "images")

        size_str = "-"
        if self.canvas._image:
            size_str = f"{self.canvas._image.width()}x{self.canvas._image.height()}"

        self.inspector.update_properties({
            "file": file_name,
            "split": split_name,
            "size": size_str,
            "count": len(self.project.current_annotations),
        })

        self.inspector.update_annotation_list(
            self.project.current_annotations, self.project.class_names
        )
        self.inspector.sync_list_selection(self.project.selected_ids)

        selected_ids = self.project.selected_ids
        if selected_ids:
            for ann in self.project.current_annotations:
                if ann.id in selected_ids:
                    self.inspector.set_selected_annotation(ann)
                    break
        else:
            self.inspector.set_selected_annotation(None)

        self._update_split_stats_display()

    def _update_split_stats_display(self):
        if not self.project.split_map:
            self.inspector.update_split_stats(-1, 0, 0)
            return
        counts = {"train": 0, "val": 0, "test": 0}
        for s in self.project.split_map.values():
            counts[s] = counts.get(s, 0) + 1
        self.inspector.update_split_stats(counts["train"], counts["val"], counts["test"])

    # ==================== Save / Open Project ====================

    def _save(self):
        self.file_ctrl.save_project(parent_widget=self)

    def _confirm_project_replacement(self) -> bool:
        if not self.project.is_modified:
            return True
        reply = QMessageBox.question(
            self,
            tr("msg.unsaved_title"),
            tr("msg.unsaved_body"),
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
        )
        if reply == QMessageBox.Save:
            return self.file_ctrl.save_project(parent_widget=self)
        return reply == QMessageBox.Discard

    def _open_project(self):
        if not self._confirm_project_replacement():
            return
        if self.file_ctrl.open_project(parent_widget=self):
            self._apply_loaded_project()

    def _apply_loaded_project(self) -> None:
        self.explorer.set_classes(self.project.class_names)
        self.inspector.set_class_names(self.project.class_names)
        if self.project.class_names:
            self.explorer.set_selected_class(min(self.project.class_names.keys()))

        if self.project.image_files:
            directory = self.project.image_files[0].parent
            self.state_manager._state.current_file = directory
            self.state_manager._state.total_frames = len(self.project.image_files)
            saved_frame = max(
                0, min(self.project._current_frame_index, len(self.project.image_files) - 1)
            )
            self._previous_frame = saved_frame
            self.state_manager.set_frame(saved_frame)
            self._update_frame_label()
            self._refresh_explorer_list()
            self._refresh_top_bar_counts()
            self._load_frame(saved_frame)
        elif self.project.video:
            video = self.project.video
            path = Path(video["path"])
            total_frames = int(video.get("total_frames", 0) or 0)
            fps = float(video.get("fps", 30.0) or 30.0)
            self.state_manager._state.current_file = path
            self.state_manager._state.total_frames = total_frames
            self.state_manager._state.fps = fps
            saved_frame = max(0, min(self.project._current_frame_index, max(total_frames - 1, 0)))
            self._previous_frame = saved_frame
            self.state_manager.set_frame(saved_frame)
            self._update_frame_label()
            self._refresh_top_bar_counts()
            self._show_status(
                tr("status.video_info_simple", name=path.name, frames=total_frames), 4000
            )
            if self.project.video_capture is not None:
                self._load_frame(saved_frame)

    # ==================== Menu Actions ====================

    def _undo(self):
        self.ann_ctrl.undo()
        self._save_frame_annotations(self.state_manager._state.current_frame)
        self._update_inspector()
        self._refresh_top_bar_counts()
        self._refresh_explorer_list()

    def _redo(self):
        self.ann_ctrl.redo()
        self._save_frame_annotations(self.state_manager._state.current_frame)
        self._update_inspector()
        self._refresh_top_bar_counts()
        self._refresh_explorer_list()

    def _delete_selected(self):
        self.ann_ctrl.delete_selected()
        self._save_frame_annotations(self.state_manager._state.current_frame)
        self._update_inspector()
        self._refresh_top_bar_counts()
        self._refresh_explorer_list()

    def _toggle_explorer(self):
        self.explorer.setVisible(not self.explorer.isVisible())

    def _toggle_inspector(self):
        self._right_stack.setVisible(not self._right_stack.isVisible())

    def _toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    # ==================== Export Functions ====================

    def _export_yolo_dataset(self):
        if not self.project.frame_annotations and not self.project.image_files:
            QMessageBox.warning(self, tr("common.warning"), tr("msg.no_data_export"))
            return
        result = self.export_ctrl.export_batch("yolo", parent_widget=self)
        if result:
            extra = result.get("skip_message") or ""
            QMessageBox.information(
                self,
                tr("msg.export_success_title"),
                tr(
                    "msg.export_yolo_done",
                    train=result.get("train", 0),
                    val=result.get("val", 0),
                    test=result.get("test", 0),
                )
                + (f"\n{extra}" if extra else ""),
            )

    def _get_exporter(self, format_type: str):
        return self.export_ctrl._get_exporter(format_type)

    def _export_current_frame(self, format_type: str):
        if self.canvas._image is None and self._current_image_path is None:
            QMessageBox.warning(self, tr("common.warning"), tr("msg.no_image_loaded"))
            return
        if not self.project.current_annotations:
            QMessageBox.warning(self, tr("common.warning"), tr("msg.no_anns_current"))
            return

        output_dir = QFileDialog.getExistingDirectory(
            self, tr("common.select_output_dir"), "", QFileDialog.ShowDirsOnly | QFileDialog.DontResolveSymlinks
        )
        if not output_dir:
            return
        output_dir = Path(output_dir)

        if self._current_image_path and isinstance(self._current_image_path, Path):
            image_path = self._current_image_path
        elif self.project.image_files:
            idx = self.state_manager._state.current_frame
            image_path = (
                self.project.image_files[idx]
                if 0 <= idx < len(self.project.image_files)
                else self.project.image_files[0]
            )
        else:
            QMessageBox.warning(self, tr("common.warning"), tr("msg.cannot_determine_img_path"))
            return

        annotations = [
            {
                "class_id": ann.class_id,
                "bbox": ann.bbox,
                "polygon": ann.polygon,
                "confidence": ann.confidence,
                "visible": ann.visible,
            }
            for ann in self.project.current_annotations
            if ann.visible
        ]

        try:
            exporter = self._get_exporter(format_type)
            exporter.set_classes(self.project.class_names)
            output_path = exporter.export_current_frame(annotations, image_path, output_dir)
            self._show_status(tr("status.exported_to", path=output_path), 5000)
            QMessageBox.information(
                self, tr("msg.export_success_title"), tr("status.exported_to", path=output_path)
            )
        except Exception as e:
            QMessageBox.critical(
                self, tr("msg.export_failed_title"), tr("msg.export_failed_body", err=str(e))
            )

    def _export_batch(self, format_type: str):
        if not self.project.frame_annotations and not self.project.image_files:
            QMessageBox.warning(self, tr("common.warning"), tr("msg.no_anns_export"))
            return
        result = self.export_ctrl.export_batch(format_type, parent_widget=self)
        if result:
            lines = [tr("msg.export_batch_done")]
            for split in ("train", "val", "test"):
                lines.append(f"{split.capitalize()}: {result.get(split, 0)}")
            QMessageBox.information(self, tr("msg.export_success_title"), "\n".join(lines))

    def _export_mask_current(self):
        if self.canvas._image is None and self._current_image_path is None:
            QMessageBox.warning(self, tr("common.warning"), tr("msg.no_image_loaded"))
            return

        if self._current_image_path and isinstance(self._current_image_path, Path):
            current_file = self._current_image_path
        elif self.project.image_files:
            idx = self.state_manager._state.current_frame
            if 0 <= idx < len(self.project.image_files):
                current_file = self.project.image_files[idx]
            else:
                QMessageBox.warning(self, tr("common.warning"), tr("msg.cannot_determine_img_path"))
                return
        else:
            QMessageBox.warning(self, tr("common.warning"), tr("msg.cannot_determine_img_path"))
            return

        annotations = self._get_visible_annotation_dicts()
        if not annotations:
            QMessageBox.warning(self, tr("common.warning"), tr("msg.no_anns_current"))
            return

        has_polygon = any(a.get("polygon") for a in annotations)
        if not has_polygon:
            reply = QMessageBox.question(
                self,
                tr("common.tip"),
                tr("msg.mask_no_poly_current"),
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply == QMessageBox.No:
                return

        output_dir = QFileDialog.getExistingDirectory(self, tr("common.select_output_dir"))
        if not output_dir:
            return

        exporter = MaskExporter(output_dir)
        exporter.set_classes(self.project.class_names)

        try:
            results = exporter.export_single(annotations, current_file, Path(output_dir))
            if not results:
                QMessageBox.critical(self, tr("msg.export_failed_title"), tr("msg.mask_export_empty"))
                return
            count = len(results)
            png_count = len(list(Path(output_dir).rglob("*.png")))
            self._show_status(tr("status.mask_exported", count=count, pngs=png_count), 5000)
            QMessageBox.information(
                self,
                tr("msg.export_success_title"),
                tr("msg.mask_export_ok", out_dir=output_dir, count=count),
            )
        except Exception as e:
            QMessageBox.critical(
                self, tr("msg.export_failed_title"), tr("msg.mask_export_err", err=str(e))
            )

    def _export_mask_batch(self):
        if not self.project.frame_annotations and not self.project.image_files:
            QMessageBox.warning(self, tr("common.warning"), tr("msg.no_anns_export"))
            return

        output_dir = QFileDialog.getExistingDirectory(self, tr("common.select_output_root"))
        if not output_dir:
            return

        data = self._collect_export_data()
        if not data:
            QMessageBox.warning(self, tr("common.warning"), tr("msg.no_data_export"))
            return

        polygon_count = 0
        total_count = 0
        for _, anns in data:
            for a in anns:
                total_count += 1
                if a.get("polygon"):
                    polygon_count += 1
        if polygon_count == 0 and total_count > 0:
            reply = QMessageBox.question(
                self,
                tr("common.tip"),
                tr("msg.mask_no_poly_batch", total=total_count),
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply == QMessageBox.No:
                return

        exporter = MaskExporter(output_dir)
        exporter.set_classes(self.project.class_names)

        split_map = self._get_or_configure_split(len(data))
        if split_map is None:
            return

        try:
            success, total, split_counts = exporter.export_batch(
                data, Path(output_dir), split_map=split_map
            )
            if success == 0:
                QMessageBox.critical(
                    self, tr("msg.export_failed_title"), tr("msg.mask_batch_empty", total=total)
                )
                return
            png_count = len(list(Path(output_dir).rglob("*.png")))
            msg = tr("msg.mask_batch_ok", success=success, total=total)
            if split_counts:
                msg += (
                    f"\n\nTrain: {split_counts.get('train', 0)} | "
                    f"Val: {split_counts.get('val', 0)} | "
                    f"Test: {split_counts.get('test', 0)}"
                )
            msg += tr("msg.mask_batch_png_count", count=png_count)
            self._show_status(msg.replace("\n", " "), 5000)
            QMessageBox.information(self, tr("msg.export_success_title"), msg)
        except Exception as e:
            QMessageBox.critical(
                self, tr("msg.export_failed_title"), tr("msg.mask_batch_err", err=str(e))
            )

    def _export_yolo_seg_dataset(self):
        if not self.project.frame_annotations and not self.project.image_files:
            QMessageBox.warning(self, tr("common.warning"), tr("msg.no_data_export"))
            return
        result = self.export_ctrl.export_batch("yolo_seg", parent_widget=self)
        if result:
            extra = result.get("skip_message") or ""
            QMessageBox.information(
                self,
                tr("msg.export_success_title"),
                tr(
                    "msg.export_yolo_seg_done",
                    train=result.get("train", 0),
                    val=result.get("val", 0),
                    test=result.get("test", 0),
                )
                + (f"\n{extra}" if extra else ""),
            )

    def _export_yolo_task(self, format_type: str, title_key: str):
        if not self.project.frame_annotations and not self.project.image_files:
            QMessageBox.warning(self, tr("common.warning"), tr("msg.no_data_export"))
            return
        result = self.export_ctrl.export_batch(format_type, parent_widget=self)
        if result:
            extra = result.get("skip_message") or ""
            QMessageBox.information(
                self,
                tr("msg.export_success_title"),
                tr(
                    "msg.export_yolo_task_done",
                    title=tr(title_key),
                    train=result.get("train", 0),
                    val=result.get("val", 0),
                    test=result.get("test", 0),
                )
                + (f"\n{extra}" if extra else ""),
            )

    def _get_or_configure_split(self, n: int) -> dict | None:
        from src.gui.dialogs.split_config_dialog import SplitConfigDialog

        dialog = SplitConfigDialog(n, self)
        if dialog.exec() == QDialog.Accepted:
            split_map = dialog.compute_split(n)
            self.project.set_split_map(split_map)
            return split_map
        return None

    def _get_visible_annotation_dicts(self) -> list:
        return [
            {
                "class_id": ann.class_id,
                "bbox": ann.bbox,
                "polygon": ann.polygon,
                "confidence": ann.confidence,
                "visible": ann.visible,
                "kind": getattr(ann, "kind", "bbox"),
                "obb": getattr(ann, "obb", None),
                "keypoints": getattr(ann, "keypoints", None),
            }
            for ann in self.project.current_annotations
        ]

    def _collect_export_data(self) -> list:
        data = []
        for idx, img_path in enumerate(self.project.image_files or []):
            annotations = self.project.frame_annotations.get(idx, [])
            std_anns = self._normalize_annotations(annotations)
            if std_anns:
                data.append((img_path, std_anns))
        return data

    def _normalize_annotations(self, annotations: list) -> list:
        result = []
        for ann in annotations:
            if isinstance(ann, dict):
                result.append(ann)
            elif hasattr(ann, "class_id"):
                result.append({
                    "class_id": ann.class_id,
                    "bbox": ann.bbox,
                    "polygon": getattr(ann, "polygon", None),
                    "confidence": getattr(ann, "confidence", 1.0),
                    "visible": getattr(ann, "visible", True),
                })
        return result

    # ==================== Detect Mode ====================

    def _set_app_mode(self, mode: AppMode) -> None:
        if not self._product.feature_detect_mode and mode is AppMode.DETECT:
            return
        self.detect_ctrl.set_mode(mode)

    def _on_app_mode_changed(self, mode_value: str) -> None:
        self._apply_app_mode(AppMode(mode_value))

    def _apply_app_mode(self, mode: AppMode) -> None:
        is_detect = mode is AppMode.DETECT and self._product.feature_detect_mode
        self.top_bar.set_mode_checked(is_detect)
        self.canvas.set_overlay_visibility(
            show_annotations=not is_detect,
            show_detections=is_detect,
        )
        self._right_stack.setCurrentIndex(1 if is_detect else 0)
        self.inspector.set_tools_enabled(not is_detect)
        if is_detect:
            self._sam_commit_action.setEnabled(False)
            self.inspector.set_sam_commit_available(False)

        self._refresh_detect_overlays()
        if is_detect:
            self._show_status(tr("status.detect_mode"), 4000)
        else:
            self._show_status(tr("status.annotate_mode"), 2000)

    def _detect_frame_key(self) -> str:
        frame = self.state_manager._state.current_frame
        path = self._current_image_path or self.state_manager.state.current_file
        if path:
            return f"{path}#{frame}"
        return f"frame:{frame}"

    def _run_detect(self) -> None:
        if not self._product.feature_detect_mode:
            return
        if self.canvas._image is None:
            QMessageBox.warning(self, tr("common.warning"), tr("msg.no_image_loaded"))
            return
        if self.model_ctrl.get_active_detector() is None:
            QMessageBox.warning(self, tr("common.warning"), tr("msg.load_detector_first"))
            return

        self._set_app_mode(AppMode.DETECT)
        dialog = DetectDialog(
            image=self.canvas._image,
            grounding_model=self.model_ctrl.get_grounding_model(),
            model_ctrl=self.model_ctrl,
            parent=self,
            project_class_names=self.project.class_names,
        )
        if dialog.exec() != QDialog.Accepted:
            return

        results = dialog.get_results()
        w, h = self.canvas._image.width(), self.canvas._image.height()
        source = str(self._current_image_path or self.state_manager.state.current_file or "")
        self.detect_ctrl.store_results(
            frame_key=self._detect_frame_key(),
            results=results,
            prompt=dialog.get_prompt(),
            box_threshold=dialog.get_box_threshold(),
            text_threshold=dialog.get_text_threshold(),
            image_width=w,
            image_height=h,
            source_path=source,
        )
        self._show_status(tr("status.detect_preview_count", count=len(results)), 4000)

    def _refresh_detect_overlays(self) -> None:
        if not hasattr(self, "detect_ctrl"):
            return
        key = self._detect_frame_key()
        if self.detect_ctrl.state.active_key != key:
            self.detect_ctrl.state.set_active_key(key)
        frame = self.detect_ctrl.state.get_frame(key)
        visible = self.detect_ctrl.state.visible_results(key) if frame else []
        score = self.detect_ctrl.state.score_filter
        self.canvas.set_detection_overlays(visible, score_filter=score)
        self.detect_panel.set_results(visible)
        self.detect_panel.set_score_filter(score)

    def _on_detect_score_filter(self, threshold: float) -> None:
        visible = self.detect_ctrl.state.visible_results()
        self.canvas.set_detection_overlays(visible, score_filter=threshold)
        self.detect_panel.set_results(visible)

    def _clear_detect_preview(self) -> None:
        self.detect_ctrl.clear(self._detect_frame_key())
        self._show_status(tr("status.detect_cleared"), 2000)

    def _export_detect_json(self) -> None:
        if not self.detect_ctrl.state.has_any():
            QMessageBox.information(self, tr("common.tip"), tr("msg.no_detect_export"))
            return
        path, _ = QFileDialog.getSaveFileName(
            self, tr("msg.export_detect_json"), "detections.json", tr("common.json_filter")
        )
        if not path:
            return
        out = self.detect_ctrl.export_json(Path(path), tool_name=self._product.app_name)
        self._show_status(tr("status.exported_to", path=out), 4000)

    def _export_detect_csv(self) -> None:
        if not self.detect_ctrl.state.has_any():
            QMessageBox.information(self, tr("common.tip"), tr("msg.no_detect_export"))
            return
        path, _ = QFileDialog.getSaveFileName(
            self, tr("msg.export_detect_csv"), "detections.csv", tr("common.csv_filter")
        )
        if not path:
            return
        out = self.detect_ctrl.export_csv(Path(path))
        self._show_status(tr("status.exported_to", path=out), 4000)

    def _export_detect_overlay(self) -> None:
        frame = self.detect_ctrl.state.get_frame()
        if frame is None or not frame.results:
            QMessageBox.information(self, tr("common.tip"), tr("msg.no_detect_current"))
            return
        image_path = Path(frame.source_path) if frame.source_path else None
        if image_path is None or not image_path.is_file():
            cur = self._current_image_path
            if isinstance(cur, Path) and cur.is_file():
                image_path = cur
            else:
                QMessageBox.warning(self, tr("common.warning"), tr("msg.cannot_locate_source_img"))
                return
        path, _ = QFileDialog.getSaveFileName(
            self, tr("msg.export_overlay_title"), f"{image_path.stem}_detect.png", tr("common.png_filter")
        )
        if not path:
            return
        out = self.detect_ctrl.export_active_overlay(image_path, Path(path))
        if out is None:
            QMessageBox.warning(self, tr("common.failed"), tr("msg.overlay_export_failed"))
            return
        self._show_status(tr("status.overlay_exported", path=out), 4000)

    def _convert_detect_to_annotations(self) -> None:
        results = self.detect_ctrl.state.visible_results()
        if not results:
            QMessageBox.information(self, tr("common.tip"), tr("msg.no_detect_convert"))
            return
        reply = QMessageBox.question(
            self,
            tr("msg.convert_title"),
            replace_warning_message(
                tr("msg.convert_base", count=len(results)),
                has_polygons=frames_have_polygons([self.project.current_annotations]),
            ),
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        self.project._sync_current_to_frame()
        self.project.current_annotations.clear()
        self.project.clear_selection()
        self.project.blockSignals(True)
        try:
            added, skipped = self._add_auto_annotations(results)
            self._save_frame_annotations(self.state_manager._state.current_frame)
        finally:
            self.project.blockSignals(False)
            self.project.current_annotations_changed.emit(self.project.visible_annotations)

        self._set_app_mode(AppMode.ANNOTATE)
        self._update_inspector()
        self._refresh_top_bar_counts()
        self._refresh_explorer_list()
        self.canvas.update()
        msg = (
            tr("status.converted_count_skipped", added=added, skipped=skipped)
            if skipped
            else tr("status.converted_count", added=added)
        )
        self._show_status(msg, 4000)

    # ==================== Batch & Dialog Tools ====================

    def _process_video(self):
        if self.project.video_capture is None or not self.project.video_capture.isOpened():
            QMessageBox.warning(self, tr("common.warning"), tr("msg.open_video_first"))
            return
        if not self.model_ctrl.is_grounding_loaded():
            QMessageBox.warning(self, tr("common.warning"), tr("msg.model_not_loaded"))
            return

        video_path = str(self.state_manager.state.current_file)
        dialog = ProcessVideoDialog(
            video_path,
            self.model_ctrl.get_grounding_model(),
            self,
            model_ctrl=self.model_ctrl,
        )
        if dialog.exec() == QDialog.Accepted:
            results = dialog.get_results()
            if self._product.feature_detect_mode:
                for frame_idx, payload in results.get("annotations", {}).items():
                    auto_results = payload.get("auto_results") or []
                    if not auto_results:
                        continue
                    source = payload.get("image_path", "")
                    key = f"{self.state_manager.state.current_file}#{frame_idx}"
                    self.detect_ctrl.store_results(
                        frame_key=key,
                        results=auto_results,
                        prompt="",
                        box_threshold=0.0,
                        text_threshold=0.0,
                        image_width=int(payload.get("image_width") or 0),
                        image_height=int(payload.get("image_height") or 0),
                        source_path=source,
                    )
                self._set_app_mode(AppMode.DETECT)
                self._refresh_detect_overlays()
            self._show_status(
                tr("status.video_done", count=len(results["annotations"])), 5000
            )

    def _auto_annotate(self):
        if self.model_ctrl.get_active_detector() is None:
            QMessageBox.warning(self, tr("common.warning"), tr("msg.auto_load_detector"))
            return

        has_multiple = len(self.project.image_files) > 1 if self.project.image_files else False
        if not has_multiple and self.canvas._image is None:
            QMessageBox.warning(self, tr("common.warning"), tr("msg.no_image_loaded"))
            return

        dialog = AutoAnnotateDialog(
            grounding_model=self.model_ctrl.get_grounding_model(),
            sam_model=self.model_ctrl.get_sam_model(),
            parent=self,
            batch_mode=has_multiple,
            image_files=self.project.image_files if has_multiple else None,
            model_ctrl=self.model_ctrl,
            project_class_names=self.project.class_names,
        )

        if dialog.exec() == QDialog.Accepted:
            session_log = {
                "session_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "mode": "batch" if dialog.is_batch_mode() else "single",
                "parameters": {
                    "prompt": dialog.get_prompt(),
                    "box_threshold": dialog.get_box_threshold(),
                    "text_threshold": dialog.get_text_threshold(),
                },
                "results": [],
            }

            if dialog.is_batch_mode():
                batch_results = dialog.get_batch_results()
                current_idx = self.state_manager._state.current_frame
                groups = [
                    list(self.project.current_annotations)
                    if frame_idx == current_idx
                    else list(self.project.frame_annotations.get(frame_idx, []))
                    for frame_idx in batch_results
                ]
                if frames_have_polygons(groups):
                    msg = replace_warning_message(
                        tr("msg.auto_replace_batch", count=len(batch_results)),
                        has_polygons=True,
                        polygon_frame_count=count_frames_with_polygons(groups),
                    )
                    if (
                        QMessageBox.question(
                            self, tr("msg.auto_title"), msg, QMessageBox.Yes | QMessageBox.No
                        )
                        != QMessageBox.Yes
                    ):
                        return

                total_added = 0
                total_skipped = 0
                for frame_idx, annotations in batch_results.items():
                    if frame_idx < len(self.project.image_files):
                        self.state_manager.set_frame(frame_idx)
                        self.project.current_annotations.clear()
                        self.project.clear_selection()
                        frame_added = 0
                        frame_skipped = 0
                        if annotations:
                            added, skipped = self._add_auto_annotations(annotations)
                            frame_added = added
                            frame_skipped = skipped
                            total_added += added
                            total_skipped += skipped
                        session_log["results"].append({
                            "frame_index": frame_idx,
                            "image_name": self.project.image_files[frame_idx].name,
                            "added": frame_added,
                            "skipped": frame_skipped,
                            "total_detected": len(annotations) if annotations else 0,
                        })
                        self._save_frame_annotations(frame_idx)

                split_result = dialog.get_split_result()
                if split_result:
                    self.project.set_split_map(split_result)
                    session_log["split_result"] = split_result
                    self._update_split_stats_display()

                session_log["summary"] = {
                    "total_frames_processed": len(batch_results),
                    "total_annotations_added": total_added,
                    "total_skipped": total_skipped,
                    "split_applied": split_result is not None,
                }
                self._update_inspector()
                self._refresh_explorer_list()
                self._refresh_top_bar_counts()
                status_msg = (
                    tr(
                        "status.batch_done_skipped",
                        frames=len(batch_results),
                        added=total_added,
                        skipped=total_skipped,
                    )
                    if total_skipped
                    else tr(
                        "status.batch_done",
                        frames=len(batch_results),
                        added=total_added,
                    )
                )
                self._show_status(status_msg, 5000)
                self._on_frame_changed(self.state_manager._state.current_frame)
            else:
                annotations = dialog.get_annotations()
                session_log["results"].append({
                    "frame_index": self.state_manager._state.current_frame,
                    "image_name": str(self._current_image_path)
                    if self._current_image_path
                    else "current_frame",
                    "added": 0,
                    "skipped": 0,
                    "total_detected": len(annotations) if annotations else 0,
                })
                if annotations:
                    if frames_have_polygons([self.project.current_annotations]):
                        if (
                            QMessageBox.question(
                                self,
                                tr("msg.auto_title"),
                                tr("warn.polygon_replace_note"),
                                QMessageBox.Yes | QMessageBox.No,
                            )
                            != QMessageBox.Yes
                        ):
                            return
                    self.project._sync_current_to_frame()
                    self.project.current_annotations.clear()
                    self.project.clear_selection()
                    self.project.blockSignals(True)
                    added = skipped = 0
                    try:
                        added, skipped = self._add_auto_annotations(annotations)
                        self._save_frame_annotations(self.state_manager._state.current_frame)
                    finally:
                        self.project.blockSignals(False)
                        self.project.current_annotations_changed.emit(
                            self.project.visible_annotations
                        )
                    session_log["results"][0]["added"] = added
                    session_log["results"][0]["skipped"] = skipped
                    session_log["summary"] = {
                        "total_frames_processed": 1,
                        "total_annotations_added": added,
                        "total_skipped": skipped,
                        "split_applied": False,
                    }
                    self._update_inspector()
                    self._refresh_explorer_list()
                    self._refresh_top_bar_counts()
                    self.canvas.update()
                    self._show_status(tr("status.single_added", added=added), 3000)

            session_log["session_end_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self._auto_annotation_logs.append(session_log)

    def _refine_segmentation_current(self):
        if self.canvas._image is None:
            QMessageBox.warning(self, tr("common.warning"), tr("msg.no_image_loaded"))
            return
        anns = list(self.project.current_annotations)
        if not anns:
            QMessageBox.information(self, tr("common.tip"), tr("msg.no_boxes_refine"))
            return
        if not self.model_ctrl.ensure_sam3_loaded(self):
            self._show_status(tr("status.refine_cancelled"), 4000)
            return

        from .dialogs.auto_annotate_dialog import _qimage_to_pil

        pil = _qimage_to_pil(self.canvas._image)
        if pil is None:
            QMessageBox.warning(self, tr("common.warning"), tr("msg.cannot_read_image"))
            return

        pairs = [(a.id, a.bbox) for a in anns]
        prompt = _prompt_from_class_names(self.project.class_names, [a.class_id for a in anns])
        sam = self.model_ctrl.get_sam_model()
        self._refine_expected_frame = self.state_manager._state.current_frame
        self._show_status(tr("status.refine_running"), 0)
        self._refine_worker = RefineSegmentationWorker(
            sam, pil, pairs, prompt=prompt, model_ctrl=self.model_ctrl
        )
        self._refine_worker.progress.connect(lambda msg: self._show_status(msg, 0))
        self._refine_worker.error.connect(self._on_refine_current_error)
        self._refine_worker.finished.connect(self._on_refine_current_finished)
        self._refine_worker.start()

    def _on_refine_current_error(self, err: str):
        self._refine_expected_frame = None
        QMessageBox.critical(self, tr("msg.refine_failed_title"), err)
        self._show_status(tr("status.refine_failed"), 4000)

    def _on_refine_current_finished(self, results: list):
        expected = getattr(self, "_refine_expected_frame", None)
        current = self.state_manager._state.current_frame
        self._refine_expected_frame = None
        if expected is not None and current != expected:
            QMessageBox.warning(
                self,
                tr("msg.refine_discarded_title"),
                tr("msg.refine_discarded_body", expected=expected, current=current),
            )
            self._show_status(tr("status.refine_discarded"), 5000)
            return
        updated = self.ann_ctrl.apply_polygons_batch(results)
        self._update_inspector()
        self.canvas.update()
        self._show_status(tr("status.refine_done", count=updated), 4000)

    def _refine_segmentation_batch(self):
        if not self.project.image_files:
            QMessageBox.warning(self, tr("common.warning"), tr("msg.no_images_loaded"))
            return
        self.ann_ctrl.save_current_frame_to_project()

        jobs = []
        for frame_idx, path in enumerate(self.project.image_files):
            anns = self.project.frame_annotations.get(frame_idx, [])
            pairs = []
            class_ids = []
            for a in anns:
                if hasattr(a, "bbox"):
                    pairs.append((a.id, a.bbox))
                    class_ids.append(a.class_id)
                elif isinstance(a, dict) and "bbox" in a:
                    pairs.append((a.get("id", -1), tuple(a["bbox"])))
                    class_ids.append(a.get("class_id", 0))
            if not pairs:
                continue
            jobs.append({
                "frame_idx": frame_idx,
                "image_path": path,
                "pairs": pairs,
                "prompt": _prompt_from_class_names(self.project.class_names, class_ids),
            })

        if not jobs:
            QMessageBox.information(self, tr("common.tip"), tr("msg.no_images_with_boxes"))
            return

        dialog = RefineSegmentationDialog(self.model_ctrl, jobs, parent=self)
        if dialog.exec() != QDialog.Accepted:
            return

        results_by_frame = dialog.get_results()
        total_updated = 0
        current_frame = self.state_manager._state.current_frame
        for frame_idx, pairs in results_by_frame.items():
            total_updated += self.ann_ctrl.apply_polygons_to_frame(
                frame_idx, pairs, record_history=True
            )

        self._load_frame_annotations(current_frame)
        self._update_inspector()
        self.canvas.update()
        self._show_status(
            tr("status.refine_batch_done", frames=len(results_by_frame), count=total_updated),
            5000,
        )

    def _open_image_resize(self):
        ImageResizeDialog(self).exec()

    def _open_image_split(self):
        ImageSplitDialog(self).exec()

    def _replace_class_labels(self):
        if not self.project.image_files:
            QMessageBox.warning(self, tr("common.warning"), tr("msg.no_images_loaded"))
            return
        if not self.project.class_names:
            QMessageBox.information(self, tr("common.tip"), tr("msg.no_classes_registered"))
            return
        total_annotations = sum(len(anns) for anns in self.project.frame_annotations.values())
        if total_annotations == 0:
            QMessageBox.information(self, tr("common.tip"), tr("msg.no_annotations_yet"))
            return

        dialog = ReplaceClassDialog(self.project.class_names, self)
        if dialog.exec() != QDialog.Accepted:
            return

        source_class_id = dialog.get_source_class_id()
        target_name = dialog.get_target_class_name()
        current_only = dialog.is_current_image_only()

        if not target_name:
            QMessageBox.warning(self, tr("common.warning"), tr("msg.enter_target_class"))
            return

        target_class_id = self._resolve_target_class_id(target_name)
        if source_class_id >= 0 and source_class_id == target_class_id:
            QMessageBox.warning(
                self, tr("common.warning"), tr("msg.same_source_target", name=target_name)
            )
            return

        if current_only:
            self._replace_class_in_current_frame(source_class_id, target_class_id, target_name)
        else:
            self._replace_class_all_frames(source_class_id, target_class_id, target_name)

    def _resolve_target_class_id(self, target_name):
        target_lower = target_name.lower()
        for cid, cname in self.project.class_names.items():
            if cname.lower() == target_lower:
                return cid
        new_id = max(self.project.class_names.keys(), default=-1) + 1
        self.project.class_names[new_id] = target_name
        self.explorer.add_class(target_name, new_id)
        self.inspector.set_class_names(self.project.class_names)
        return new_id

    def _replace_class_in_current_frame(self, source_class_id, target_class_id, target_name):
        self.project.enable_history(False)
        replaced_count = 0
        for ann in self.project.current_annotations:
            if source_class_id < 0 or ann.class_id == source_class_id:
                ann.class_id = target_class_id
                replaced_count += 1
        self.project.enable_history(True)

        if replaced_count == 0:
            self._show_status(tr("status.replace_none_matched"), 3000)
            return

        if source_class_id >= 0:
            self._maybe_remove_orphan_class(source_class_id)
        self._ensure_class_registered(target_class_id, target_name)
        self._save_frame_annotations(self.state_manager._state.current_frame)

        self.explorer.set_classes(self.project.class_names)
        self.inspector.set_class_names(self.project.class_names)
        self._update_inspector()
        self.project.current_annotations_changed.emit(self.project.visible_annotations)
        self.canvas.update()
        self._show_status(
            tr("status.replace_done", count=replaced_count, name=target_name), 5000
        )

    def _replace_class_all_frames(self, source_class_id, target_class_id, target_name):
        scope_desc = (
            tr("msg.all_classes_scope")
            if source_class_id < 0
            else tr(
                "msg.single_class_scope",
                name=self.project.class_names.get(source_class_id, tr("common.unknown")),
            )
        )
        reply = QMessageBox.warning(
            self,
            tr("msg.confirm_global_replace_title"),
            tr(
                "msg.confirm_global_replace_body",
                count=len(self.project.image_files),
                scope=scope_desc,
                target=target_name,
            ),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        current_frame = self.state_manager._state.current_frame
        self._save_frame_annotations(current_frame)
        total_replaced = 0
        frames_affected = 0

        for frame_idx, frame_data in self.project.frame_annotations.items():
            replaced = False
            normalized = []
            for raw_ann in frame_data:
                ann = self.project._coerce_annotation(raw_ann)
                if source_class_id < 0 or ann.class_id == source_class_id:
                    ann.class_id = target_class_id
                    total_replaced += 1
                    replaced = True
                normalized.append(ann)
            self.project.frame_annotations[frame_idx] = normalized
            if replaced:
                frames_affected += 1

        if total_replaced:
            self.project._mark_dirty()
        if source_class_id >= 0:
            self._maybe_remove_orphan_class(source_class_id)
        self._ensure_class_registered(target_class_id, target_name)
        self._load_frame_annotations(current_frame)

        self.explorer.set_classes(self.project.class_names)
        self.inspector.set_class_names(self.project.class_names)
        self._update_inspector()
        self.project.current_annotations_changed.emit(self.project.visible_annotations)
        self.canvas.update()
        self._show_status(
            tr(
                "status.replace_all_done",
                count=total_replaced,
                name=target_name,
                frames=frames_affected,
                total=len(self.project.image_files),
            ),
            5000,
        )

    def _maybe_remove_orphan_class(self, class_id):
        if class_id not in self.project.class_names:
            return
        for frame_data in self.project.frame_annotations.values():
            for raw_ann in frame_data:
                if self.project._coerce_annotation(raw_ann).class_id == class_id:
                    return
        self.project.remove_class(class_id)
        self.explorer.remove_class(class_id)

    # ==================== Model Menu Actions ====================

    def _load_grounding_model(self):
        if self.model_ctrl.is_grounding_loading() or self.model_ctrl.is_onnx_yolo_loading():
            return
        busy_msg = get_inference_busy_message()

        started = self.model_ctrl.load_grounding_dino(str(_get_project_root()))
        if not started:
            self._show_status(busy_msg, 5000)
            QMessageBox.warning(self, tr("msg.cannot_switch_model"), busy_msg)
            return
        model = self.model_ctrl.get_grounding_model()
        if model is None:
            return
        if model.is_loaded():
            self._refresh_model_summary()
            self._show_status(tr("status.gdino_loaded"), 3000)
        else:
            try:
                model.loading_progress.disconnect(self._on_model_loading)
            except RuntimeError:
                pass
            try:
                model.loading_finished.disconnect(self._on_model_loaded)
            except RuntimeError:
                pass
            model.loading_progress.connect(self._on_model_loading)
            model.loading_finished.connect(self._on_model_loaded)
            self._show_model_load_progress()
            self._show_status(tr("status.gdino_loading"), 0)

    def _unload_grounding_model(self):
        busy_msg = get_inference_busy_message()

        if not self.model_ctrl.unload_grounding_dino():
            self._show_status(busy_msg, 5000)
            QMessageBox.warning(self, tr("msg.cannot_unload"), busy_msg)
            return
        self._refresh_model_summary()
        self._show_status(tr("status.gdino_unloaded"), 3000)

    def _load_sam_model(self):
        if self.model_ctrl.is_sam3_loading():
            self._show_status(tr("status.sam3_loading"), 0)
            return
        if self.model_ctrl.is_sam3_loaded():
            self._sync_model_action_states()
            self._refresh_model_summary()
            self._show_status(tr("status.sam3_loaded"), 3000)
            return
        busy_msg = get_inference_busy_message()

        model = self.model_ctrl.get_sam_model()
        if model is None:
            from .models.sam3_model import SAM3Model

            model = SAM3Model()
            self.model_ctrl.set_sam_model(model)
        try:
            model.loading_progress.disconnect(self._on_model_loading)
        except RuntimeError:
            pass
        try:
            model.loading_finished.disconnect(self._on_sam3_loaded)
        except RuntimeError:
            pass
        model.loading_progress.connect(self._on_model_loading)
        model.loading_finished.connect(self._on_sam3_loaded)

        self._show_model_load_progress()
        self._show_status(tr("status.sam3_loading"), 0)
        started = self.model_ctrl.load_sam3(self)
        if not started:
            self._hide_model_load_progress()
            msg = (
                busy_msg
                if self.model_ctrl.is_inference_busy
                else tr("status.sam3_load_cancelled")
            )
            self._show_status(msg, 4000)
            if self.model_ctrl.is_inference_busy:
                QMessageBox.warning(self, tr("msg.cannot_switch_model"), busy_msg)

    def _on_sam3_loaded(self, success: bool):
        self._hide_model_load_progress()
        self._sync_model_action_states()
        self._refresh_model_summary()
        if success:
            self._show_status(tr("status.sam3_loaded"), 3000)
        else:
            err = self.model_ctrl.get_last_sam_error() or tr("common.unknown")
            self._show_status(tr("status.sam3_load_failed", err=err), 5000)

    def _unload_sam_model(self):
        busy_msg = get_inference_busy_message()

        if not self.model_ctrl.unload_sam3():
            self._show_status(busy_msg, 5000)
            QMessageBox.warning(self, tr("msg.cannot_unload"), busy_msg)
            return
        self._refresh_model_summary()
        self._show_status(tr("status.sam3_unloaded"), 3000)

    def _load_onnx_yolo_model(self):
        if self.model_ctrl.is_onnx_yolo_loading() or self.model_ctrl.is_grounding_loading():
            return
        from .models.detector_protocol import get_onnx_runtime_missing_message
        from .models.onnx_yolo_model import OnnxYoloModel

        busy_msg = get_inference_busy_message()
        ort_msg = get_onnx_runtime_missing_message()

        if not OnnxYoloModel.is_available():
            QMessageBox.warning(self, tr("msg.cannot_load_yolo"), ort_msg)
            return
        path, _ = QFileDialog.getOpenFileName(
            self, tr("msg.select_yolo_onnx"), "", tr("common.onnx_filter")
        )
        if not path:
            return
        model = OnnxYoloModel(path)
        self.model_ctrl.set_onnx_yolo_model(model)
        try:
            model.loading_progress.disconnect(self._on_model_loading)
        except RuntimeError:
            pass
        try:
            model.loading_finished.disconnect(self._on_onnx_yolo_loaded)
        except RuntimeError:
            pass
        model.loading_progress.connect(self._on_model_loading)
        model.loading_finished.connect(self._on_onnx_yolo_loaded)
        self._show_model_load_progress()
        self._show_status(tr("status.yolo_loading"), 0)
        started = self.model_ctrl.load_onnx_yolo(path, self)
        if not started:
            self._hide_model_load_progress()
            msg = busy_msg if self.model_ctrl.is_inference_busy else ort_msg
            self._show_status(msg, 4000)
            if self.model_ctrl.is_inference_busy:
                QMessageBox.warning(self, tr("msg.cannot_switch_model"), busy_msg)
            elif not OnnxYoloModel.is_available():
                QMessageBox.warning(self, tr("msg.cannot_load_yolo"), ort_msg)

    def _on_onnx_yolo_loaded(self, success: bool):
        self._hide_model_load_progress()
        self._refresh_model_summary()
        if success:
            self._show_status(tr("status.yolo_loaded"), 3000)
            return
        model = self.model_ctrl.get_onnx_yolo_model()
        err = (
            model.get_last_error()
            if model is not None and hasattr(model, "get_last_error")
            else tr("common.unknown")
        )
        self._show_status(tr("status.yolo_load_failed", err=err), 5000)

    def _unload_onnx_yolo_model(self):
        busy_msg = get_inference_busy_message()

        if not self.model_ctrl.unload_onnx_yolo():
            self._show_status(busy_msg, 5000)
            QMessageBox.warning(self, tr("msg.cannot_unload"), busy_msg)
            return
        self._refresh_model_summary()
        self._show_status(tr("status.yolo_unloaded"), 3000)

    def _show_model_status(self):
        dlg = ModelStatusDialog(
            self.model_ctrl,
            on_load_grounding=self._load_grounding_model,
            on_unload_grounding=self._unload_grounding_model,
            on_load_sam=self._load_sam_model,
            on_unload_sam=self._unload_sam_model,
            on_load_yolo=self._load_onnx_yolo_model,
            on_unload_yolo=self._unload_onnx_yolo_model,
            parent=self,
        )
        dlg.exec()

    def _show_shortcuts(self):
        ShortcutsDialog(self).exec()

    def _show_about(self):
        AboutDialog(self).exec()

    def _export_logs(self):
        log_data = {
            "export_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "session_info": {
                "current_file": str(self.state_manager._state.current_file)
                if self.state_manager._state.current_file
                else None,
                "total_frames": self.state_manager._state.total_frames,
                "current_frame": self.state_manager._state.current_frame,
                "device": self._device,
            },
            "classes": self.project.class_names.copy(),
            "split_stats": {},
            "annotations_by_frame": {},
            "operation_history": [],
            "auto_annotation_sessions": self._auto_annotation_logs.copy(),
        }

        if self.project.split_map:
            split_counts = {"train": 0, "val": 0, "test": 0}
            for split in self.project.split_map.values():
                split_counts[split] = split_counts.get(split, 0) + 1
            log_data["split_stats"] = split_counts

        for frame_idx, frame_data in self.project.frame_annotations.items():
            annotations = [self.project._coerce_annotation(ann) for ann in frame_data]
            log_data["annotations_by_frame"][str(frame_idx)] = {
                "count": len(annotations),
                "split": self.project.split_map.get(frame_idx, "unknown"),
                "annotations": [
                    {
                        "id": ann.id,
                        "class_id": ann.class_id,
                        "class_name": self.project.class_names.get(ann.class_id, "unknown"),
                        "confidence": ann.confidence,
                        "bbox": ann.bbox,
                        "visible": ann.visible,
                    }
                    for ann in annotations
                ],
            }

        history = self.project.get_history()
        for idx, action in enumerate(history):
            log_data["operation_history"].append({
                "index": idx,
                "type": action.type if hasattr(action, "type") else "unknown",
                "description": action.description if hasattr(action, "description") else str(action),
                "annotation_count": len(action.annotations) if hasattr(action, "annotations") else 0,
            })

        default_filename = f"annotation_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        file_path, _ = QFileDialog.getSaveFileName(
            self, tr("msg.export_logs_title"), default_filename, tr("common.json_filter")
        )
        if not file_path:
            return

        try:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(log_data, f, ensure_ascii=False, indent=2)

            total_annotations = sum(len(anns) for anns in self.project.frame_annotations.values())
            auto_sessions = len(self._auto_annotation_logs)
            auto_total_added = sum(
                session.get("summary", {}).get("total_annotations_added", 0)
                for session in self._auto_annotation_logs
            )

            summary = tr(
                "msg.export_logs_html",
                filename=Path(file_path).name,
                total_frames=log_data["session_info"]["total_frames"],
                ann_frames=len(self.project.frame_annotations),
                total_anns=total_annotations,
                classes=len(self.project.class_names),
                history=len(history),
                sessions=auto_sessions,
                auto_total=auto_total_added,
            )
            QMessageBox.information(self, tr("msg.export_success_title"), summary)
            self._show_status(tr("status.log_exported", path=file_path), 5000)
        except Exception as e:
            QMessageBox.critical(
                self, tr("msg.export_failed_title"), tr("msg.export_logs_err", err=str(e))
            )

    def _on_project_dirty_changed(self, is_modified: bool):
        title = self._product.window_title
        if is_modified:
            title = f"* {title}"
        self.setWindowTitle(title)
        self.top_bar.set_dirty(is_modified)

    def _disconnect_language_notifier(self) -> None:
        try:
            language_notifier().language_changed.disconnect(self._on_language_changed)
        except (RuntimeError, TypeError):
            pass

    def _disconnect_model_ctrl_signals(self) -> None:
        ctrl = getattr(self, "model_ctrl", None)
        if ctrl is None:
            return
        for sig_name, slot in (
            ("loading_state_changed", self._on_ctrl_loading_state_changed),
            ("loading_progress_changed", self._on_ctrl_loading_progress_changed),
            ("model_status_changed", self._on_ctrl_model_status_changed),
        ):
            sig = getattr(ctrl, sig_name, None)
            if sig is not None:
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass

    def closeEvent(self, event):
        if self.project.is_modified:
            reply = QMessageBox.question(
                self,
                tr("msg.unsaved_title"),
                tr("msg.unsaved_body"),
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            )
            if reply == QMessageBox.Save:
                if self.file_ctrl.save_project(parent_widget=self):
                    self._disconnect_language_notifier()
                    self._disconnect_model_ctrl_signals()
                    event.accept()
                else:
                    event.ignore()
            elif reply == QMessageBox.Discard:
                self._disconnect_language_notifier()
                self._disconnect_model_ctrl_signals()
                event.accept()
            else:
                event.ignore()
        else:
            self._disconnect_language_notifier()
            self._disconnect_model_ctrl_signals()
            event.accept()
