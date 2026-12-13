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
from PySide6.QtGui import QAction, QIcon, QImage, QKeySequence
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


def _get_project_root() -> Path:
    """获取项目根目录，兼容 PyInstaller 打包（sys._MEIPASS）和源码运行（__file__）。"""
    if getattr(_sys, "frozen", False):
        return Path(_sys._MEIPASS)
    return Path(__file__).resolve().parents[2]


from src.product_config import get_product_config

from .components.canvas_widget import CanvasWidget, Tool
from .components.detect_panel import DetectPanel
from .components.explorer_panel import ExplorerPanel
from .components.inspector_panel import InspectorPanel
from .components.nav_rail import NavRail
from .components.playback_bar import PlaybackBar
from .components.top_bar import TopBar
from .controllers.annotation_controller import AnnotationController
from .controllers.detect_controller import DetectController
from .controllers.export_controller import ExportController
from .controllers.file_controller import FileController
from .controllers.model_controller import ModelController
from .controllers.playback_controller import PlaybackController
from .controllers.quick_detect_runner import QuickDetectWorker
from .controllers.sam_click_controller import SamClickController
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

        # ---- Export submenu (shared by File menu and TopBar Export button) ----
        export_menu = QMenu("导出", self)
        export_menu.setToolTipsVisible(True)

        voc_menu = QMenu("导出 LabelImg/VOC XML", export_menu)
        voc_menu.addAction("当前帧", lambda: self._export_current_frame("voc"))
        voc_menu.addAction("批量导出", lambda: self._export_batch("voc"))
        export_menu.addMenu(voc_menu)

        coco_menu = QMenu("导出 COCO 数据集", export_menu)
        coco_menu.addAction("当前帧", lambda: self._export_current_frame("coco"))
        coco_menu.addAction("批量导出", lambda: self._export_batch("coco"))
        export_menu.addMenu(coco_menu)

        export_menu.addSeparator()

        mask_menu = QMenu("导出 Mask 图像", export_menu)
        mask_menu.addAction("当前帧", self._export_mask_current)
        mask_menu.addAction("批量导出", self._export_mask_batch)
        export_menu.addMenu(mask_menu)

        yolo_menu = QMenu("导出 YOLO 数据集", export_menu)
        yolo_menu.addAction("检测格式 (bbox)", self._export_yolo_dataset)
        yolo_menu.addAction("分割格式 (polygon)", self._export_yolo_seg_dataset)
        yolo_menu.addAction("姿态格式 (pose)", lambda: self._export_yolo_task("yolo_pose", "YOLO 姿态"))
        yolo_menu.addAction("旋转框格式 (OBB)", lambda: self._export_yolo_task("yolo_obb", "YOLO OBB"))
        export_menu.addMenu(yolo_menu)

        self._export_menu = export_menu
        self.top_bar.set_export_menu(export_menu)

        # ---- File Menu ----
        file_menu = QMenu("文件", self)
        file_menu.addAction("打开视频...", self._open_video, QKeySequence.Open)
        file_menu.addAction("打开图片目录...", self._open_images, QKeySequence("Ctrl+Shift+O"))
        file_menu.addSeparator()
        file_menu.addAction("保存", self._save, QKeySequence.Save)
        file_menu.addAction("打开项目...", self._open_project, QKeySequence("Ctrl+Shift+P"))
        file_menu.addSeparator()
        file_menu.addMenu(export_menu)

        import_menu = QMenu("导入已标注数据集", file_menu)
        import_menu.addAction("导入 YOLO 数据集", self._import_yolo_dataset)
        import_menu.addAction("导入 VOC 数据集", self._import_voc_dataset)
        import_menu.addAction("导入 COCO 数据集", self._import_coco_dataset)
        file_menu.addMenu(import_menu)

        file_menu.addSeparator()
        file_menu.addAction("导出日志...", self._export_logs)
        file_menu.addSeparator()
        file_menu.addAction("退出", self.close, QKeySequence.Quit)

        # ---- Edit Menu ----
        edit_menu = QMenu("编辑", self)
        undo_act = edit_menu.addAction("撤销", self._undo, QKeySequence.Undo)
        redo_act = edit_menu.addAction("重做", self._redo, QKeySequence.Redo)
        # Register on MainWindow so Ctrl+Z/Ctrl+Y work without a visible QMenuBar
        self.addAction(undo_act)
        self.addAction(redo_act)
        edit_menu.addSeparator()
        edit_menu.addAction("删除选中", self._delete_selected, QKeySequence.Delete)
        edit_menu.addAction("替换类别标签...", self._replace_class_labels)
        edit_menu.addSeparator()
        edit_menu.addAction("图片缩放...", self._open_image_resize)
        edit_menu.addAction("图片切分...", self._open_image_split)

        # ---- View Menu ----
        view_menu = QMenu("视图", self)
        view_menu.addAction("切换资源管理器", self._toggle_explorer, QKeySequence("Ctrl+B"))
        view_menu.addAction("切换检查器", self._toggle_inspector, QKeySequence("Ctrl+Shift+B"))
        view_menu.addAction("适配画布视图", self.canvas.fit_to_viewport)
        view_menu.addSeparator()
        view_menu.addAction("全屏", self._toggle_fullscreen, QKeySequence.FullScreen)

        # ---- Model Menu ----
        model_menu = QMenu("模型", self)
        model_menu.addAction("自动标注...", self._auto_annotate)
        if self._product.feature_detect_mode:
            model_menu.addAction("Detect 当前帧...", self._run_detect)
        model_menu.addAction("处理视频...", self._process_video)
        model_menu.addAction("对当前图补分割", self._refine_segmentation_current)
        model_menu.addAction("批量补分割...", self._refine_segmentation_batch)
        model_menu.addSeparator()
        model_menu.addAction("加载 GroundingDINO", self._load_grounding_model)
        model_menu.addAction("卸载 GroundingDINO", self._unload_grounding_model)
        model_menu.addSeparator()
        model_menu.addAction("加载 SAM3", self._load_sam_model)
        model_menu.addAction("卸载 SAM3", self._unload_sam_model)
        model_menu.addSeparator()
        model_menu.addAction("加载自定义 YOLO...", self._load_onnx_yolo_model)
        model_menu.addAction("卸载自定义 YOLO", self._unload_onnx_yolo_model)
        model_menu.addSeparator()
        model_menu.addAction("查看模型状态", self._show_model_status)

        # ---- Help Menu ----
        help_menu = QMenu("帮助", self)
        help_menu.addAction("快捷键", self._show_shortcuts, QKeySequence("Ctrl+?"))
        help_menu.addAction("关于", self._show_about)

        self.nav_rail.set_menu("file", file_menu)
        self.nav_rail.set_menu("edit", edit_menu)
        self.nav_rail.set_menu("view", view_menu)
        self.nav_rail.set_menu("model", model_menu)
        self.nav_rail.set_menu("help", help_menu)

        self._sam_commit_action = QAction("确认分割", self)
        self._sam_commit_action.setToolTip("将当前 SAM 预览写入工程 (Enter)")
        self._sam_commit_action.setEnabled(False)

    def _setup_status_bar(self) -> None:
        self.statusBar().hide()
        self._show_status("就绪", 2500)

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
        self.project.selection_changed.connect(self.canvas.set_selected_ids)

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
        self._show_model_load_progress()
        if "使用设备:" in message:
            device = message.split("使用设备:")[-1].strip()
            self._device = device.upper()
            self.top_bar.set_device(device)
        self._show_status(f"正在加载模型: {message}", 0)

    def _on_model_loaded(self, success: bool) -> None:
        self._hide_model_load_progress()
        self._refresh_model_summary()
        if success:
            self._show_status("模型加载成功", 3000)
        else:
            self._show_status("模型加载失败", 5000)

    def _refresh_model_summary(self) -> None:
        if not hasattr(self, "model_ctrl"):
            return
        status = self.model_ctrl.get_model_status()
        active = self.model_ctrl.get_active_detector()
        if active == "onnx_yolo" or status.get("onnx_yolo"):
            det_name = "自定义 YOLO"
            self.canvas.floating_ai_bar.set_closed_set_mode(True)
        elif status.get("grounding_dino"):
            det_name = "GroundingDINO"
            self.canvas.floating_ai_bar.set_closed_set_mode(False)
        else:
            det_name = "未加载检测器"
            self.canvas.floating_ai_bar.set_closed_set_mode(False)

        sam_part = "SAM3 ✓" if status.get("sam3") else "SAM3"
        self.top_bar.set_model_summary(f"{det_name} · {sam_part}")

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
        menu.addAction("打开图片目录...", self._open_images)
        menu.addAction("打开视频...", self._open_video)
        menu.addAction("打开项目 (.gsproj)...", self._open_project)
        menu.addSeparator()
        menu.addAction("导入 YOLO 数据集...", self._import_yolo_dataset)
        menu.addAction("导入 VOC 数据集...", self._import_voc_dataset)
        menu.addAction("导入 COCO 数据集...", self._import_coco_dataset)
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
                self, "未加载检测模型", "请先在左侧「模型」菜单中加载 GroundingDINO 或自定义 YOLO。"
            )
            return
        if self.model_ctrl.is_inference_busy:
            from .controllers.model_controller import INFERENCE_BUSY_MESSAGE

            QMessageBox.warning(self, "推理忙碌", INFERENCE_BUSY_MESSAGE)
            return

        is_closed_set = hasattr(detector, "class_names_list")
        if not is_closed_set and not prompt.strip():
            QMessageBox.warning(self, "提示", "请输入文本提示词（例如: person, car）。")
            return

        sam_model = None
        if use_sam3:
            if self.model_ctrl.ensure_sam3_loaded(self):
                sam_model = self.model_ctrl.get_sam_model()
                self._refresh_model_summary()
            else:
                self._show_status("SAM3 未加载，本次仅运行检测框", 4000)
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
            self._show_status("检测期间已切换帧，结果已丢弃", 4000)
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
            self._show_status(f"Detect 预览：{len(results)} 个目标", 4000)
            return

        if not results:
            self._show_status("未检测到匹配目标", 3000)
            return

        added, skipped = self._add_auto_annotations(results)
        self._save_frame_annotations(current_frame)
        self._update_inspector()
        self._refresh_explorer_list()
        self._refresh_top_bar_counts()
        self.canvas.update()
        msg = f"已检测并添加 {added} 个标注"
        if skipped:
            msg += f"，跳过 {skipped}"
        self._show_status(msg, 4000)

    def _on_floating_ai_failed(self, err: str) -> None:
        self.canvas.floating_ai_bar.set_busy(False)
        QMessageBox.critical(self, "检测失败", err)
        self._show_status("单帧检测失败", 4000)

    # ==================== Dataset Import ====================

    def _import_yolo_dataset(self):
        root_dir = QFileDialog.getExistingDirectory(
            self, "选择数据集根目录（含 images/ 和 labels/）", ""
        )
        if not root_dir:
            return

        root = Path(root_dir)
        image_path = root / "images"
        label_path = root / "labels"

        if not image_path.is_dir() or not label_path.is_dir():
            QMessageBox.warning(
                self,
                "无效目录",
                "未找到 images/ 和 labels/ 子目录。\n"
                "请选择包含这两个子目录的数据集根目录（与导出 YOLO 后的目录一致）。",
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
                    "需要选择格式",
                    "未在 data.yaml 中找到 task / kpt_shape，不能把姿态或旋转框静默当成多边形。",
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
            QMessageBox.critical(self, "导入失败", f"导入时发生错误:\n{str(e)}")

    def _import_voc_dataset(self):
        root_dir = QFileDialog.getExistingDirectory(
            self, "选择数据集根目录（含 Annotations/ 和 JPEGImages/）", ""
        )
        if not root_dir:
            return

        root = Path(root_dir)
        image_dir = root / "JPEGImages"
        label_dir = root / "Annotations"

        if not image_dir.is_dir() or not label_dir.is_dir():
            QMessageBox.warning(
                self,
                "无效目录",
                "未找到 Annotations/ 和 JPEGImages/ 子目录。\n请选择包含这两个子目录的根目录。",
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
            QMessageBox.critical(self, "导入失败", f"导入时发生错误:\n{str(e)}")

    def _import_coco_dataset(self):
        root_dir = QFileDialog.getExistingDirectory(
            self, "选择数据集根目录（含 annotations/ 和 images/）", ""
        )
        if not root_dir:
            return

        root = Path(root_dir)
        image_dir = root / "images"
        label_dir = root / "annotations"

        if not image_dir.is_dir() or not label_dir.is_dir():
            QMessageBox.warning(
                self,
                "无效目录",
                "未找到 annotations/ 和 images/ 子目录。\n请选择包含这两个子目录的根目录。",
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
            QMessageBox.critical(self, "导入失败", f"导入时发生错误:\n{str(e)}")

    def _show_import_result(
        self, result, format_name: str, image_files, frame_annotations, class_names, split_map
    ):
        msg = f"[{format_name}] 导入完成\n\n{result.summary()}"
        if result.parse_errors:
            msg += f"\n\n共 {len(result.parse_errors)} 个警告"

        reply = QMessageBox.question(
            self,
            "导入结果",
            msg + "\n\n是否在新窗口中打开？",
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
                f"已导入: {len(self.project.image_files)} 张图片, "
                f"{sum(len(a) for a in self.project.frame_annotations.values())} 个标注, "
                f"{len(self.project.class_names)} 个类别",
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
            f"视频: {path.name} | {meta['total_frames']} 帧 | {meta['fps']:.1f} fps",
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
        self._show_status(f"目录: {directory.name} | {len(files)} 张图片", 4000)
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
            "创建标注类别",
            "使用矩形/多边形工具前，请先创建一个类别（例如: person, car）：",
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
        self._show_status("请先创建类别后再使用绘制工具", 3500)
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
            self._show_status(
                "OBB 旋转框：支持通过「文件 → 导入/导出 YOLO OBB」读写与画布可视化预览", 5000
            )
        elif key == "pose":
            self._show_status(
                "Pose 姿态关键点：支持 YOLO-Pose / COCO Keypoints 导入导出与画布渲染", 5000
            )

    def _on_tool_changed(self, tool: Tool):
        self.canvas.set_tool(tool)
        self.explorer.set_selected_tool(tool.value)
        self.inspector.set_selected_tool(tool.value)

        tool_labels = {
            Tool.SELECT: "选择",
            Tool.RECTANGLE: "矩形标注",
            Tool.POLYGON: "多边形绘制",
            Tool.ERASER: "删除标注",
            Tool.SAM_CLICK: "SAM 点选",
        }
        self._show_status(f"当前工具: {tool_labels.get(tool, tool.value)}", 2000)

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
        self._show_status(f"多边形标注已创建 [{ann.id}], {len(polygon)} 个顶点", 3000)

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
        self._show_status("已显示标注" if visible else "已隐藏标注", 1800)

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
        self._show_status(f"已添加类别: {name}", 2000)

    def _on_class_renamed(self, class_id: int, new_name: str):
        self.project.class_names[class_id] = new_name
        self.ann_ctrl.rename_class(class_id, new_name)
        self.inspector.set_class_names(self.project.class_names)
        self._update_inspector()
        self.canvas.update()
        self._show_status(f"已重命名类别为: {new_name}", 2000)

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
            self._show_status(f"已删除 {len(ids)} 个标注", 2000)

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
            "未保存的修改",
            "当前项目有未保存的修改，是否保存？",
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
            self._show_status(f"视频: {path.name} | {total_frames} 帧", 4000)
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
            QMessageBox.warning(self, "警告", "没有数据可导出")
            return
        result = self.export_ctrl.export_batch("yolo", parent_widget=self)
        if result:
            extra = result.get("skip_message") or ""
            QMessageBox.information(
                self,
                "导出成功",
                "YOLO 数据集已导出。\n"
                f"Train: {result.get('train', 0)} 张\n"
                f"Val: {result.get('val', 0)} 张\n"
                f"Test: {result.get('test', 0)} 张"
                + (f"\n{extra}" if extra else ""),
            )

    def _get_exporter(self, format_type: str):
        return self.export_ctrl._get_exporter(format_type)

    def _export_current_frame(self, format_type: str):
        if self.canvas._image is None and self._current_image_path is None:
            QMessageBox.warning(self, "警告", "未加载图片")
            return
        if not self.project.current_annotations:
            QMessageBox.warning(self, "警告", "当前帧没有标注")
            return

        output_dir = QFileDialog.getExistingDirectory(
            self, "选择导出目录", "", QFileDialog.ShowDirsOnly | QFileDialog.DontResolveSymlinks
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
            QMessageBox.warning(self, "警告", "无法确定图片路径")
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
            self._show_status(f"已导出到: {output_path}", 5000)
            QMessageBox.information(self, "导出成功", f"标注已导出到:\n{output_path}")
        except Exception as e:
            QMessageBox.critical(self, "导出失败", f"导出时出错:\n{str(e)}")

    def _export_batch(self, format_type: str):
        if not self.project.frame_annotations and not self.project.image_files:
            QMessageBox.warning(self, "警告", "没有可导出的标注")
            return
        result = self.export_ctrl.export_batch(format_type, parent_widget=self)
        if result:
            lines = ["批量导出完成。"]
            for split in ("train", "val", "test"):
                lines.append(f"{split.capitalize()}: {result.get(split, 0)} 张")
            QMessageBox.information(self, "导出成功", "\n".join(lines))

    def _export_mask_current(self):
        if self.canvas._image is None and self._current_image_path is None:
            QMessageBox.warning(self, "警告", "未加载图片")
            return

        if self._current_image_path and isinstance(self._current_image_path, Path):
            current_file = self._current_image_path
        elif self.project.image_files:
            idx = self.state_manager._state.current_frame
            if 0 <= idx < len(self.project.image_files):
                current_file = self.project.image_files[idx]
            else:
                QMessageBox.warning(self, "警告", "无法确定图片路径")
                return
        else:
            QMessageBox.warning(self, "警告", "无法确定图片路径")
            return

        annotations = self._get_visible_annotation_dicts()
        if not annotations:
            QMessageBox.warning(self, "警告", "当前帧没有标注")
            return

        has_polygon = any(a.get("polygon") for a in annotations)
        if not has_polygon:
            reply = QMessageBox.question(
                self,
                "提示",
                "当前帧标注没有分割 mask 数据。\n是否继续导出（仅输出空白图像）？",
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply == QMessageBox.No:
                return

        output_dir = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if not output_dir:
            return

        exporter = MaskExporter(output_dir)
        exporter.set_classes(self.project.class_names)

        try:
            results = exporter.export_single(annotations, current_file, Path(output_dir))
            if not results:
                QMessageBox.critical(self, "导出失败", "Mask 导出失败：未能写入任何输出文件。")
                return
            count = len(results)
            png_count = len(list(Path(output_dir).rglob("*.png")))
            self._show_status(f"Mask 已导出 ({count} 个模式, {png_count} 个文件)", 5000)
            QMessageBox.information(
                self, "导出成功", f"Mask 图像已导出到:\n{output_dir}\n\n共生成 {count} 个文件。"
            )
        except Exception as e:
            QMessageBox.critical(self, "导出失败", f"导出 Mask 时出错:\n{str(e)}")

    def _export_mask_batch(self):
        if not self.project.frame_annotations and not self.project.image_files:
            QMessageBox.warning(self, "警告", "没有可导出的标注")
            return

        output_dir = QFileDialog.getExistingDirectory(self, "选择输出根目录")
        if not output_dir:
            return

        data = self._collect_export_data()
        if not data:
            QMessageBox.warning(self, "警告", "没有可导出的数据")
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
                "提示",
                f"共 {total_count} 个标注，但都没有分割 mask (polygon) 数据。\n"
                "请确认已使用 SAM3 进行分割标注。\n\n是否仍要导出（将生成空白图像）？",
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
                    self, "导出失败", f"批量 Mask 导出失败：没有成功导出任何图片（0/{total}）。"
                )
                return
            png_count = len(list(Path(output_dir).rglob("*.png")))
            msg = f"批量导出完成: {success}/{total}\n"
            if split_counts:
                msg += (
                    f"\nTrain: {split_counts.get('train', 0)} | "
                    f"Val: {split_counts.get('val', 0)} | "
                    f"Test: {split_counts.get('test', 0)}"
                )
            msg += f"\n\n生成 PNG 文件: {png_count} 个"
            self._show_status(msg.replace("\n", " "), 5000)
            QMessageBox.information(self, "导出成功", msg)
        except Exception as e:
            QMessageBox.critical(self, "导出失败", f"批量导出时出错:\n{str(e)}")

    def _export_yolo_seg_dataset(self):
        if not self.project.frame_annotations and not self.project.image_files:
            QMessageBox.warning(self, "警告", "没有数据可导出")
            return
        result = self.export_ctrl.export_batch("yolo_seg", parent_widget=self)
        if result:
            extra = result.get("skip_message") or ""
            QMessageBox.information(
                self,
                "导出成功",
                "YOLO 分割数据集已导出。\n"
                f"Train: {result.get('train', 0)} 张\n"
                f"Val: {result.get('val', 0)} 张\n"
                f"Test: {result.get('test', 0)} 张"
                + (f"\n{extra}" if extra else ""),
            )

    def _export_yolo_task(self, format_type: str, title: str):
        if not self.project.frame_annotations and not self.project.image_files:
            QMessageBox.warning(self, "警告", "没有数据可导出")
            return
        result = self.export_ctrl.export_batch(format_type, parent_widget=self)
        if result:
            extra = result.get("skip_message") or ""
            QMessageBox.information(
                self,
                "导出成功",
                f"{title} 数据集已导出。\n"
                f"Train: {result.get('train', 0)} 张\n"
                f"Val: {result.get('val', 0)} 张\n"
                f"Test: {result.get('test', 0)} 张"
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
            self._show_status("Detect 模式：结果仅预览，不写入工程", 4000)
        else:
            self._show_status("Annotate 模式", 2000)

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
            QMessageBox.warning(self, "警告", "未加载图片")
            return
        if self.model_ctrl.get_active_detector() is None:
            QMessageBox.warning(self, "警告", "请先加载检测模型")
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
        self._show_status(f"Detect 预览：{len(results)} 个目标", 4000)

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
        self._show_status("已清除 Detect 预览", 2000)

    def _export_detect_json(self) -> None:
        if not self.detect_ctrl.state.has_any():
            QMessageBox.information(self, "提示", "没有可导出的 Detect 结果")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出 Detect JSON", "detections.json", "JSON (*.json)"
        )
        if not path:
            return
        out = self.detect_ctrl.export_json(Path(path), tool_name=self._product.app_name)
        self._show_status(f"已导出: {out}", 4000)

    def _export_detect_csv(self) -> None:
        if not self.detect_ctrl.state.has_any():
            QMessageBox.information(self, "提示", "没有可导出的 Detect 结果")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出 Detect CSV", "detections.csv", "CSV (*.csv)"
        )
        if not path:
            return
        out = self.detect_ctrl.export_csv(Path(path))
        self._show_status(f"已导出: {out}", 4000)

    def _export_detect_overlay(self) -> None:
        frame = self.detect_ctrl.state.get_frame()
        if frame is None or not frame.results:
            QMessageBox.information(self, "提示", "当前帧没有 Detect 结果")
            return
        image_path = Path(frame.source_path) if frame.source_path else None
        if image_path is None or not image_path.is_file():
            cur = self._current_image_path
            if isinstance(cur, Path) and cur.is_file():
                image_path = cur
            else:
                QMessageBox.warning(self, "警告", "无法定位源图片路径，无法导出叠加图")
                return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出叠加图", f"{image_path.stem}_detect.png", "PNG (*.png)"
        )
        if not path:
            return
        out = self.detect_ctrl.export_active_overlay(image_path, Path(path))
        if out is None:
            QMessageBox.warning(self, "失败", "叠加图导出失败")
            return
        self._show_status(f"已导出叠加图: {out}", 4000)

    def _convert_detect_to_annotations(self) -> None:
        results = self.detect_ctrl.state.visible_results()
        if not results:
            QMessageBox.information(self, "提示", "没有可转入的检测结果")
            return
        reply = QMessageBox.question(
            self,
            "转入标注",
            replace_warning_message(
                f"将用 {len(results)} 个 Detect 结果替换当前帧标注，并切换到 Annotate 模式。继续？",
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
        msg = f"已转入 {added} 个标注"
        if skipped:
            msg += f"，跳过 {skipped}"
        self._show_status(msg, 4000)

    # ==================== Batch & Dialog Tools ====================

    def _process_video(self):
        if self.project.video_capture is None or not self.project.video_capture.isOpened():
            QMessageBox.warning(self, "警告", "请先打开视频")
            return
        if not self.model_ctrl.is_grounding_loaded():
            QMessageBox.warning(self, "警告", "模型未加载")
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
            self._show_status(f"视频处理完成: {len(results['annotations'])} 帧", 5000)

    def _auto_annotate(self):
        if self.model_ctrl.get_active_detector() is None:
            QMessageBox.warning(self, "警告", "请先加载检测模型 (GroundingDINO 或自定义 YOLO)")
            return

        has_multiple = len(self.project.image_files) > 1 if self.project.image_files else False
        if not has_multiple and self.canvas._image is None:
            QMessageBox.warning(self, "警告", "未加载图片")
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
                        f"将替换 {len(batch_results)} 帧的已有标注。",
                        has_polygons=True,
                        polygon_frame_count=count_frames_with_polygons(groups),
                    )
                    if (
                        QMessageBox.question(self, "自动标注", msg, QMessageBox.Yes | QMessageBox.No)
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
                status_msg = f"批处理完成: {len(batch_results)} 张图片, {total_added} 个标注"
                if total_skipped:
                    status_msg += f"，跳过 {total_skipped} 条无效标签"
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
                                self, "自动标注", POLYGON_REPLACE_NOTE, QMessageBox.Yes | QMessageBox.No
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
                    self._show_status(f"已添加 {added} 个标注", 3000)

            session_log["session_end_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self._auto_annotation_logs.append(session_log)

    def _refine_segmentation_current(self):
        if self.canvas._image is None:
            QMessageBox.warning(self, "警告", "未加载图片")
            return
        anns = list(self.project.current_annotations)
        if not anns:
            QMessageBox.information(self, "提示", "当前图没有检测框，请先自动标注或手动画框。")
            return
        if not self.model_ctrl.ensure_sam3_loaded(self):
            self._show_status("SAM3 未加载，补分割已取消", 4000)
            return

        from .dialogs.auto_annotate_dialog import _qimage_to_pil

        pil = _qimage_to_pil(self.canvas._image)
        if pil is None:
            QMessageBox.warning(self, "警告", "无法读取当前图像")
            return

        pairs = [(a.id, a.bbox) for a in anns]
        prompt = _prompt_from_class_names(self.project.class_names, [a.class_id for a in anns])
        sam = self.model_ctrl.get_sam_model()
        self._refine_expected_frame = self.state_manager._state.current_frame
        self._show_status("正在对当前图补分割...", 0)
        self._refine_worker = RefineSegmentationWorker(
            sam, pil, pairs, prompt=prompt, model_ctrl=self.model_ctrl
        )
        self._refine_worker.progress.connect(lambda msg: self._show_status(msg, 0))
        self._refine_worker.error.connect(self._on_refine_current_error)
        self._refine_worker.finished.connect(self._on_refine_current_finished)
        self._refine_worker.start()

    def _on_refine_current_error(self, err: str):
        self._refine_expected_frame = None
        QMessageBox.critical(self, "补分割失败", err)
        self._show_status("补分割失败", 4000)

    def _on_refine_current_finished(self, results: list):
        expected = getattr(self, "_refine_expected_frame", None)
        current = self.state_manager._state.current_frame
        self._refine_expected_frame = None
        if expected is not None and current != expected:
            QMessageBox.warning(
                self,
                "补分割已丢弃",
                f"补分割期间已切换帧（期望 {expected}，当前 {current}），结果未写入以免写错图。\n请回到原图后重新补分割。",
            )
            self._show_status("补分割结果已丢弃（帧已切换）", 5000)
            return
        updated = self.ann_ctrl.apply_polygons_batch(results)
        self._update_inspector()
        self.canvas.update()
        self._show_status(f"补分割完成: 更新 {updated} 个多边形", 4000)

    def _refine_segmentation_batch(self):
        if not self.project.image_files:
            QMessageBox.warning(self, "警告", "未加载任何图片。")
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
            QMessageBox.information(self, "提示", "没有带检测框的图片可补分割。")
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
            f"批量补分割完成: {len(results_by_frame)} 帧, {total_updated} 个多边形", 5000
        )

    def _open_image_resize(self):
        ImageResizeDialog(self).exec()

    def _open_image_split(self):
        ImageSplitDialog(self).exec()

    def _replace_class_labels(self):
        if not self.project.image_files:
            QMessageBox.warning(self, "警告", "未加载任何图片。")
            return
        if not self.project.class_names:
            QMessageBox.information(self, "提示", "没有已注册的类别。")
            return
        total_annotations = sum(len(anns) for anns in self.project.frame_annotations.values())
        if total_annotations == 0:
            QMessageBox.information(self, "提示", "当前没有任何标注。")
            return

        dialog = ReplaceClassDialog(self.project.class_names, self)
        if dialog.exec() != QDialog.Accepted:
            return

        source_class_id = dialog.get_source_class_id()
        target_name = dialog.get_target_class_name()
        current_only = dialog.is_current_image_only()

        if not target_name:
            QMessageBox.warning(self, "警告", "请输入目标类别名称。")
            return

        target_class_id = self._resolve_target_class_id(target_name)
        if source_class_id >= 0 and source_class_id == target_class_id:
            QMessageBox.warning(
                self, "警告", f'源类别和目标类别相同 ("{target_name}")。无需替换。'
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
            self._show_status("当前图片中没有匹配的标注。", 3000)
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
        self._show_status(f'已替换 {replaced_count} 个标注的类别为 "{target_name}"', 5000)

    def _replace_class_all_frames(self, source_class_id, target_class_id, target_name):
        scope_desc = (
            "所有类别"
            if source_class_id < 0
            else f'类别 "{self.project.class_names.get(source_class_id, "未知")}"'
        )
        reply = QMessageBox.warning(
            self,
            "确认全局替换",
            f'即将在所有 {len(self.project.image_files)} 张图片中，\n'
            f'将 {scope_desc} 的标注替换为 "{target_name}"。\n\n此操作不可撤销。确定继续？',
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
            f'已替换 {total_replaced} 个标注为 "{target_name}" ({frames_affected}/{len(self.project.image_files)} 张图片)',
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
        from .controllers.model_controller import INFERENCE_BUSY_MESSAGE

        started = self.model_ctrl.load_grounding_dino(str(_get_project_root()))
        if not started:
            self._show_status(INFERENCE_BUSY_MESSAGE, 5000)
            QMessageBox.warning(self, "无法切换模型", INFERENCE_BUSY_MESSAGE)
            return
        model = self.model_ctrl.get_grounding_model()
        if model is None:
            return
        if model.is_loaded():
            self._refresh_model_summary()
            self._show_status("GroundingDINO 已加载", 3000)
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
            self._show_status("正在加载 GroundingDINO...", 0)

    def _unload_grounding_model(self):
        from .controllers.model_controller import INFERENCE_BUSY_MESSAGE

        if not self.model_ctrl.unload_grounding_dino():
            self._show_status(INFERENCE_BUSY_MESSAGE, 5000)
            QMessageBox.warning(self, "无法卸载", INFERENCE_BUSY_MESSAGE)
            return
        self._refresh_model_summary()
        self._show_status("GroundingDINO 已卸载", 3000)

    def _load_sam_model(self):
        from .controllers.model_controller import INFERENCE_BUSY_MESSAGE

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
        self._show_status("正在加载 SAM3...", 0)
        started = self.model_ctrl.load_sam3(self)
        if not started:
            self._hide_model_load_progress()
            msg = (
                INFERENCE_BUSY_MESSAGE
                if self.model_ctrl.is_inference_busy
                else "SAM3 加载已取消"
            )
            self._show_status(msg, 4000)
            if self.model_ctrl.is_inference_busy:
                QMessageBox.warning(self, "无法切换模型", INFERENCE_BUSY_MESSAGE)

    def _on_sam3_loaded(self, success: bool):
        self._hide_model_load_progress()
        self._refresh_model_summary()
        if success:
            self._show_status("SAM3 已加载", 3000)
        else:
            err = self.model_ctrl.get_last_sam_error() or "未知错误"
            self._show_status(f"SAM3 加载失败: {err}", 5000)

    def _unload_sam_model(self):
        from .controllers.model_controller import INFERENCE_BUSY_MESSAGE

        if not self.model_ctrl.unload_sam3():
            self._show_status(INFERENCE_BUSY_MESSAGE, 5000)
            QMessageBox.warning(self, "无法卸载", INFERENCE_BUSY_MESSAGE)
            return
        self._refresh_model_summary()
        self._show_status("SAM3 已卸载", 3000)

    def _load_onnx_yolo_model(self):
        from .controllers.model_controller import INFERENCE_BUSY_MESSAGE
        from .models.detector_protocol import ONNX_RUNTIME_MISSING_MESSAGE
        from .models.onnx_yolo_model import OnnxYoloModel

        if not OnnxYoloModel.is_available():
            QMessageBox.warning(self, "无法加载 YOLO", ONNX_RUNTIME_MISSING_MESSAGE)
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 YOLO 检测 ONNX", "", "YOLO ONNX (*.onnx);;所有文件 (*.*)"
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
        self._show_status("正在加载自定义 YOLO...", 0)
        started = self.model_ctrl.load_onnx_yolo(path, self)
        if not started:
            self._hide_model_load_progress()
            msg = (
                INFERENCE_BUSY_MESSAGE
                if self.model_ctrl.is_inference_busy
                else ONNX_RUNTIME_MISSING_MESSAGE
            )
            self._show_status(msg, 4000)
            if self.model_ctrl.is_inference_busy:
                QMessageBox.warning(self, "无法切换模型", INFERENCE_BUSY_MESSAGE)
            elif not OnnxYoloModel.is_available():
                QMessageBox.warning(self, "无法加载 YOLO", ONNX_RUNTIME_MISSING_MESSAGE)

    def _on_onnx_yolo_loaded(self, success: bool):
        self._hide_model_load_progress()
        self._refresh_model_summary()
        if success:
            self._show_status("自定义 YOLO 已加载", 3000)
            return
        model = self.model_ctrl.get_onnx_yolo_model()
        err = model.get_last_error() if model is not None and hasattr(model, "get_last_error") else "未知错误"
        self._show_status(f"YOLO 加载失败: {err}", 5000)

    def _unload_onnx_yolo_model(self):
        from .controllers.model_controller import INFERENCE_BUSY_MESSAGE

        if not self.model_ctrl.unload_onnx_yolo():
            self._show_status(INFERENCE_BUSY_MESSAGE, 5000)
            QMessageBox.warning(self, "无法卸载", INFERENCE_BUSY_MESSAGE)
            return
        self._refresh_model_summary()
        self._show_status("自定义 YOLO 已卸载", 3000)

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
            self, "导出日志", default_filename, "JSON 文件 (*.json);;所有文件 (*)"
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

            summary = f"""
            <h3>日志导出成功</h3>
            <p><b>导出文件:</b> {Path(file_path).name}</p>
            <ul>
            <li>总帧数: {log_data['session_info']['total_frames']}</li>
            <li>已标注帧数: {len(self.project.frame_annotations)}</li>
            <li>总标注数: {total_annotations}</li>
            <li>类别数: {len(self.project.class_names)}</li>
            <li>操作历史: {len(history)} 条</li>
            <li>自动标注会话: {auto_sessions} 次</li>
            <li>自动标注总数: {auto_total_added} 个</li>
            </ul>
            """
            QMessageBox.information(self, "导出成功", summary)
            self._show_status(f"日志已导出到: {file_path}", 5000)
        except Exception as e:
            QMessageBox.critical(self, "导出失败", f"导出日志时出错:\n{str(e)}")

    def _on_project_dirty_changed(self, is_modified: bool):
        title = self._product.window_title
        if is_modified:
            title = f"* {title}"
        self.setWindowTitle(title)
        self.top_bar.set_dirty(is_modified)

    def closeEvent(self, event):
        if self.project.is_modified:
            reply = QMessageBox.question(
                self,
                "未保存的修改",
                "当前项目有未保存的修改，是否保存？",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            )
            if reply == QMessageBox.Save:
                if self.file_ctrl.save_project(parent_widget=self):
                    event.accept()
                else:
                    event.ignore()
            elif reply == QMessageBox.Discard:
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()
