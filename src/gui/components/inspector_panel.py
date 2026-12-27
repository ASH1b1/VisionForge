"""Right-side editorial inspector: brand header, unified TOOLS, annotation index, dataset split."""
from __future__ import annotations

from typing import Dict, Optional

from PySide6.QtCore import QItemSelectionModel, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..i18n import tr
from ..styles.theme_tokens import (
    ACCENT_CINNABAR,
    ACCENT_JADE,
    BADGE_TEST,
    BG_CARD,
    BG_PAPER,
    BG_PAPER_ACTIVE,
    BG_PAPER_HOVER,
    BORDER_HAIRLINE,
    FONT_MONO,
    FONT_SERIF,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    class_color_rgb,
)
from ..utils.ui_icons import make_color_dot_icon, make_icon


class _AnnotationIndexRow(QWidget):
    """Editorial annotation row: dot + index·class·conf + mono bbox + eye button."""

    visibility_clicked = Signal(int, bool)  # ann_id, new_visible

    def __init__(
        self,
        *,
        row_num: int,
        ann,
        class_name: str,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._ann_id = int(ann.id)
        self._visible = bool(getattr(ann, "visible", True))
        self.setStyleSheet("background: transparent;")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 3, 2, 3)
        layout.setSpacing(5)

        dot = QLabel(self)
        dot.setPixmap(make_color_dot_icon(class_color_rgb(ann.class_id), 8).pixmap(10, 10))
        dot.setFixedSize(10, 10)
        dot.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        layout.addWidget(dot)

        conf = float(getattr(ann, "confidence", 1.0))
        title_lbl = QLabel(f"{row_num:02d} · {class_name} · {conf:.2f}", self)
        title_lbl.setStyleSheet(
            f"color: {INK_PRIMARY if self._visible else INK_MUTED}; font-size: 11.5px; font-weight: 500;"
        )
        title_lbl.setMinimumWidth(68)
        title_lbl.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        layout.addWidget(title_lbl, stretch=1)

        try:
            x, y, w, h = ann.bbox
            bbox_str = f"[{x:.2f},{y:.2f},{w:.2f},{h:.2f}]"
        except (TypeError, ValueError, AttributeError):
            bbox_str = "[-,-,-,-]"

        coords_lbl = QLabel(bbox_str, self)
        coords_lbl.setStyleSheet(
            f"color: {INK_SECONDARY if self._visible else INK_MUTED}; "
            f"font-family: {FONT_MONO}; font-size: 10px;"
        )
        coords_lbl.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        layout.addWidget(coords_lbl)

        self.eye_btn = QToolButton(self)
        self.eye_btn.setFixedSize(22, 22)
        self.eye_btn.setCursor(Qt.PointingHandCursor)
        self.eye_btn.setStyleSheet(
            f"""
            QToolButton {{
                background: transparent;
                border: none;
                border-radius: 4px;
            }}
            QToolButton:hover {{
                background-color: {BG_PAPER_HOVER};
            }}
            """
        )
        self._sync_eye_icon()
        self.eye_btn.clicked.connect(self._on_eye_clicked)
        layout.addWidget(self.eye_btn)

    def _sync_eye_icon(self) -> None:
        if self._visible:
            self.eye_btn.setIcon(make_icon("eye_open", INK_SECONDARY, 14))
            self.eye_btn.setToolTip(tr("inspector.hide_ann_tip"))
        else:
            self.eye_btn.setIcon(make_icon("eye_off", INK_MUTED, 14))
            self.eye_btn.setToolTip(tr("inspector.show_ann_tip"))

    def retranslate_ui(self) -> None:
        self._sync_eye_icon()

    def _on_eye_clicked(self) -> None:
        self._visible = not self._visible
        self._sync_eye_icon()
        self.visibility_clicked.emit(self._ann_id, self._visible)


class InspectorPanel(QWidget):
    """右侧面板 - 品牌抬头、统一工具区、出版物标注目录与数据集划分"""

    # Existing signals
    annotation_selected = Signal(object)      # Annotation or None
    annotation_deleted = Signal(int)          # annotation_id
    class_changed = Signal(int, int)          # annotation_id, new_class
    select_all_requested = Signal()
    invert_selection_requested = Signal()
    batch_delete_requested = Signal(set)      # set of annotation_ids
    multi_selection_changed = Signal(set)     # set of annotation_ids

    # New editorial inspector signals
    tool_selected = Signal(str)               # tool value ("select", "rectangle", "polygon", "sam_click")
    format_tool_info_requested = Signal(str)  # "obb" | "pose"
    visibility_toggled = Signal(int, bool)    # ann_id, visible
    sam_commit_requested = Signal()

    TOOL_SPECS = (
        ("select", "tool.select", "tool_select", "tool.select_tip"),
        ("rectangle", "tool.rectangle", "tool_rect", "tool.rectangle_tip"),
        ("polygon", "tool.polygon", "tool_polygon", "tool.polygon_tip"),
        ("sam_click", "tool.sam_click", "tool_sam3", "tool.sam_click_tip"),
        ("obb", "tool.obb", "tool_obb", "tool.obb_tip"),
        ("pose", "tool.pose", "tool_pose", "tool.pose_tip"),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("inspectorPanel")
        self.setMinimumWidth(255)
        self.setMaximumWidth(390)
        self._current_annotation = None
        self._class_names: Dict[int, str] = {}
        self._selected_tool = "select"
        self._image_size_str = "—"
        self._ann_count = 0
        self._tool_buttons: Dict[str, QToolButton] = {}
        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self) -> None:
        self.setStyleSheet(
            f"""
            QWidget#inspectorPanel {{
                background-color: {BG_PAPER};
                border-left: 1px solid {BORDER_HAIRLINE};
            }}
            QLabel#brandTitle {{
                font-family: {FONT_SERIF};
                font-size: 24px;
                font-weight: 700;
                color: {INK_PRIMARY};
                background: transparent;
            }}
            QLabel#brandSub {{
                font-size: 11.5px;
                color: {INK_SECONDARY};
                background: transparent;
            }}
            QLabel#inspectorSection {{
                font-size: 11.5px;
                font-weight: 600;
                color: {INK_SECONDARY};
                letter-spacing: 0.03em;
                background: transparent;
            }}
            QLabel#metaLine {{
                font-size: 11.5px;
                color: {INK_SECONDARY};
                background: transparent;
            }}
            QToolButton#inspectorToolBtn {{
                background: transparent;
                border: none;
                border-bottom: 2px solid transparent;
                border-radius: 4px;
                padding: 4px 2px;
                color: {INK_SECONDARY};
                font-size: 11px;
                font-weight: 500;
            }}
            QToolButton#inspectorToolBtn:hover {{
                background-color: {BG_PAPER_HOVER};
                color: {INK_PRIMARY};
            }}
            QToolButton#inspectorToolBtn[active="true"] {{
                color: {INK_PRIMARY};
                font-weight: 700;
                border-bottom: 2px solid {ACCENT_CINNABAR};
            }}
            QFrame#hairline {{
                background-color: {BORDER_HAIRLINE};
                max-height: 1px;
                min-height: 1px;
                border: none;
            }}
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # ==================== 1. Brand Header ====================
        brand_title = QLabel("VisionForge", self)
        brand_title.setObjectName("brandTitle")
        root.addWidget(brand_title)

        self._brand_sub = QLabel(tr("inspector.brand_sub"), self)
        self._brand_sub.setObjectName("brandSub")
        root.addWidget(self._brand_sub)
        root.addWidget(self._make_hairline())

        # ==================== 2. TOOLS ====================
        self._tools_header = QLabel(tr("inspector.tools_header"), self)
        self._tools_header.setObjectName("inspectorSection")
        root.addWidget(self._tools_header)

        tools_row = QHBoxLayout()
        tools_row.setContentsMargins(0, 0, 0, 0)
        tools_row.setSpacing(2)
        for key, label_key, icon_name, tip_key in self.TOOL_SPECS:
            btn = QToolButton(self)
            btn.setObjectName("inspectorToolBtn")
            btn.setText(tr(label_key))
            btn.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            btn.setIconSize(QSize(18, 18))
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            btn.setFixedHeight(48)
            btn.setToolTip(tr(tip_key))
            btn.setCursor(Qt.PointingHandCursor)
            btn.setProperty("iconName", icon_name)
            btn.clicked.connect(lambda _c=False, k=key: self._on_tool_btn_clicked(k))
            tools_row.addWidget(btn)
            self._tool_buttons[key] = btn
        root.addLayout(tools_row)

        # Conditional SAM3 commit prompt bar
        self._sam_bar = QFrame(self)
        self._sam_bar.setObjectName("samCommitBar")
        self._sam_bar.setStyleSheet(
            f"QFrame#samCommitBar {{ background-color: {BG_CARD}; "
            f"border: 1px solid {BORDER_HAIRLINE}; border-radius: 6px; }}"
        )
        sam_layout = QHBoxLayout(self._sam_bar)
        sam_layout.setContentsMargins(8, 5, 8, 5)
        sam_layout.setSpacing(6)
        self._sam_hint = QLabel(tr("inspector.sam_preview_ready"), self._sam_bar)
        self._sam_hint.setStyleSheet(
            f"background: transparent; border: none; color: {ACCENT_JADE}; font-size: 11px; font-weight: 600;"
        )
        sam_layout.addWidget(self._sam_hint, stretch=1)
        self._sam_commit_btn = QPushButton(tr("action.sam_commit"), self._sam_bar)
        self._sam_commit_btn.setProperty("role", "accent-jade")
        self._sam_commit_btn.setFixedHeight(24)
        self._sam_commit_btn.setCursor(Qt.PointingHandCursor)
        self._sam_commit_btn.clicked.connect(self.sam_commit_requested.emit)
        sam_layout.addWidget(self._sam_commit_btn)
        self._sam_bar.setVisible(False)
        root.addWidget(self._sam_bar)

        self.meta_label = QLabel(
            tr("inspector.meta_line", size=self._image_size_str, count=self._ann_count), self
        )
        self.meta_label.setObjectName("metaLine")
        root.addWidget(self.meta_label)
        root.addWidget(self._make_hairline())

        # Hidden compatibility widgets (used by legacy setters if queried)
        self.file_label = QLabel("-")
        self.split_label = QLabel("-")
        self.size_label = QLabel("-")
        self.count_label = QLabel("0")
        self.conf_label = QLabel("-")
        self.bbox_label = QLabel("-")
        self.class_combo = QComboBox()
        self.class_combo.currentIndexChanged.connect(self._on_class_changed)
        for hidden_w in (
            self.file_label,
            self.split_label,
            self.size_label,
            self.count_label,
            self.conf_label,
            self.bbox_label,
            self.class_combo,
        ):
            hidden_w.setVisible(False)

        # ==================== 3. ANNOTATION INDEX ====================
        self._index_header = QLabel(tr("inspector.index_header"), self)
        self._index_header.setObjectName("inspectorSection")
        root.addWidget(self._index_header)

        self._ann_stack = QStackedWidget(self)

        ann_empty = QWidget(self._ann_stack)
        ae_layout = QVBoxLayout(ann_empty)
        ae_layout.setAlignment(Qt.AlignCenter)
        self._ann_empty_label = QLabel(tr("inspector.empty_annotations"), ann_empty)
        self._ann_empty_label.setStyleSheet(f"color: {INK_MUTED}; font-size: 12px; background: transparent;")
        ae_layout.addWidget(self._ann_empty_label)
        self._ann_stack.addWidget(ann_empty)

        self.annotation_list = QListWidget(self._ann_stack)
        self.annotation_list.setSelectionMode(QListWidget.ExtendedSelection)
        self.annotation_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.annotation_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.annotation_list.customContextMenuRequested.connect(self._on_list_context_menu)
        self.annotation_list.itemClicked.connect(self._on_list_item_clicked)
        self.annotation_list.itemDoubleClicked.connect(self._on_list_item_double_clicked)
        self.annotation_list.setStyleSheet(
            f"""
            QListWidget::item {{
                border-radius: 5px;
                border-bottom: 1px solid #EAE4D7;
            }}
            QListWidget::item:selected {{
                background-color: {BG_PAPER_ACTIVE};
            }}
            """
        )
        self._ann_stack.addWidget(self.annotation_list)
        root.addWidget(self._ann_stack, stretch=1)

        root.addWidget(self._make_hairline())

        # ==================== 4. DATASET SPLIT & BATCH ====================
        self._split_header = QLabel(tr("inspector.split_header"), self)
        self._split_header.setObjectName("inspectorSection")
        root.addWidget(self._split_header)

        pills_row = QHBoxLayout()
        pills_row.setSpacing(6)
        self._split_train_label = self._make_split_pill("Train: 0", ACCENT_JADE)
        self._split_val_label = self._make_split_pill("Val: 0", ACCENT_CINNABAR)
        self._split_test_label = self._make_split_pill("Test: 0", BADGE_TEST)
        pills_row.addWidget(self._split_train_label, stretch=1)
        pills_row.addWidget(self._split_val_label, stretch=1)
        pills_row.addWidget(self._split_test_label, stretch=1)
        root.addLayout(pills_row)

        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        self.select_all_btn = QPushButton(tr("inspector.select_all"), self)
        self.invert_btn = QPushButton(tr("inspector.invert"), self)
        self.delete_btn = QPushButton(tr("inspector.delete"), self)
        self.delete_btn.setProperty("role", "secondary")
        for btn in (self.select_all_btn, self.invert_btn, self.delete_btn):
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            btn.setFixedHeight(30)
            btn.setStyleSheet("padding: 4px 6px;")
            btn.setCursor(Qt.PointingHandCursor)
            action_row.addWidget(btn)

        self.select_all_btn.clicked.connect(self._on_select_all)
        self.invert_btn.clicked.connect(self._on_invert)
        self.delete_btn.clicked.connect(self._on_delete_clicked)
        root.addLayout(action_row)

        self.set_selected_tool("select")

    def _make_hairline(self) -> QFrame:
        line = QFrame(self)
        line.setObjectName("hairline")
        line.setFrameShape(QFrame.HLine)
        return line

    def _make_split_pill(self, text: str, bg_hex: str) -> QLabel:
        lbl = QLabel(text, self)
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setFixedHeight(24)
        lbl.setStyleSheet(
            f"""
            background-color: {bg_hex};
            color: #FFFFFF;
            border-radius: 5px;
            font-size: 11px;
            font-weight: 600;
            padding: 0 6px;
            """
        )
        return lbl

    def _connect_signals(self) -> None:
        self.annotation_list.itemSelectionChanged.connect(self._on_list_selection_changed)

    # ==================== Tool Controls ====================

    def _on_tool_btn_clicked(self, key: str) -> None:
        if key in ("obb", "pose"):
            self.format_tool_info_requested.emit(key)
            return
        self.set_selected_tool(key)
        self.tool_selected.emit(key)

    def set_selected_tool(self, tool_name: str) -> None:
        self._selected_tool = tool_name
        for key, btn in self._tool_buttons.items():
            is_active = key == tool_name
            btn.setProperty("active", "true" if is_active else "false")
            icon_name = btn.property("iconName") or "tool_select"
            color = ACCENT_CINNABAR if is_active else INK_PRIMARY
            btn.setIcon(make_icon(icon_name, color, 18))
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def set_tools_enabled(self, enabled: bool) -> None:
        for key, btn in self._tool_buttons.items():
            if key in ("obb", "pose"):
                btn.setEnabled(True)
            else:
                btn.setEnabled(enabled)

    def set_sam_commit_available(self, available: bool) -> None:
        self._sam_bar.setVisible(bool(available))

    # ==================== Public Data Sync ====================

    def set_class_names(self, class_names: dict) -> None:
        self._class_names = dict(class_names or {})
        self.class_combo.blockSignals(True)
        self.class_combo.clear()
        for class_id, name in self._class_names.items():
            self.class_combo.addItem(name, class_id)
        self.class_combo.blockSignals(False)

    def set_class_options(self, class_names: list) -> None:
        self._class_names = {idx: name for idx, name in enumerate(class_names)}
        self.class_combo.blockSignals(True)
        self.class_combo.clear()
        for idx, name in enumerate(class_names):
            self.class_combo.addItem(name, idx)
        self.class_combo.blockSignals(False)

    def update_properties(self, file_info: dict) -> None:
        self.file_label.setText(file_info.get("file", "-"))
        self.split_label.setText(file_info.get("split", "-"))
        raw_size = file_info.get("size", "-")
        self._image_size_str = raw_size.replace("x", "×") if raw_size not in ("-", "", None) else "—"
        self._ann_count = int(file_info.get("count", 0))
        self.size_label.setText(raw_size)
        self.count_label.setText(str(self._ann_count))
        self.meta_label.setText(
            tr("inspector.meta_line", size=self._image_size_str, count=self._ann_count)
        )

    def retranslate_ui(self) -> None:
        self._brand_sub.setText(tr("inspector.brand_sub"))
        self._tools_header.setText(tr("inspector.tools_header"))
        for key, label_key, _icon_name, tip_key in self.TOOL_SPECS:
            btn = self._tool_buttons.get(key)
            if btn is not None:
                btn.setText(tr(label_key))
                btn.setToolTip(tr(tip_key))
        self._sam_hint.setText(tr("inspector.sam_preview_ready"))
        self._sam_commit_btn.setText(tr("action.sam_commit"))
        self.meta_label.setText(
            tr("inspector.meta_line", size=self._image_size_str, count=self._ann_count)
        )
        self._index_header.setText(tr("inspector.index_header"))
        self._ann_empty_label.setText(tr("inspector.empty_annotations"))
        self._split_header.setText(tr("inspector.split_header"))
        self.select_all_btn.setText(tr("inspector.select_all"))
        self.invert_btn.setText(tr("inspector.invert"))
        self.delete_btn.setText(tr("inspector.delete"))
        for i in range(self.annotation_list.count()):
            w = self.annotation_list.itemWidget(self.annotation_list.item(i))
            if hasattr(w, "retranslate_ui"):
                w.retranslate_ui()

    def update_annotation_list(self, annotations: list, class_names: dict = None) -> None:
        if class_names is not None:
            self._class_names = dict(class_names)
        self.annotation_list.blockSignals(True)
        self.annotation_list.clear()

        if not annotations:
            self._ann_stack.setCurrentIndex(0)
            self.annotation_list.blockSignals(False)
            return

        self._ann_stack.setCurrentIndex(1)
        for idx, ann in enumerate(annotations):
            cname = self._class_names.get(ann.class_id, f"Class {ann.class_id}")
            item = QListWidgetItem()
            item.setData(Qt.UserRole, ann)
            item.setSizeHint(QSize(0, 32))
            self.annotation_list.addItem(item)

            row_widget = _AnnotationIndexRow(
                row_num=idx + 1,
                ann=ann,
                class_name=cname,
                parent=self.annotation_list,
            )
            row_widget.visibility_clicked.connect(self.visibility_toggled.emit)
            self.annotation_list.setItemWidget(item, row_widget)

        self.annotation_list.blockSignals(False)

    def set_selected_annotation(self, annotation) -> None:
        self._current_annotation = annotation
        self.delete_btn.setEnabled(
            annotation is not None
            or len(self.annotation_list.selectedItems()) > 0
            or bool(self.annotation_list.count())
        )

        if annotation is None:
            self.conf_label.setText("-")
            self.bbox_label.setText("-")
            self.annotation_list.clearSelection()
            return

        self.conf_label.setText(f"{annotation.confidence:.3f}")
        try:
            if hasattr(annotation, "bbox") and annotation.bbox is not None:
                x, y, w, h = annotation.bbox
                self.bbox_label.setText(f"({x:.3f}, {y:.3f}, {w:.3f}, {h:.3f})")
            else:
                self.bbox_label.setText("-")
        except (TypeError, ValueError):
            self.bbox_label.setText("(invalid)")

        class_id = annotation.class_id
        self.class_combo.blockSignals(True)
        try:
            found = False
            for i in range(self.class_combo.count()):
                if self.class_combo.itemData(i) == class_id:
                    self.class_combo.setCurrentIndex(i)
                    found = True
                    break
            if not found:
                self.class_combo.addItem(f"Class {class_id}", class_id)
                self.class_combo.setCurrentIndex(self.class_combo.count() - 1)
        finally:
            self.class_combo.blockSignals(False)

        for i in range(self.annotation_list.count()):
            item = self.annotation_list.item(i)
            ann = item.data(Qt.UserRole)
            if ann and ann.id == annotation.id:
                self.annotation_list.setCurrentItem(item, QItemSelectionModel.NoUpdate)
                break

    def clear_detail_view(self) -> None:
        self._current_annotation = None
        self.conf_label.setText("-")
        self.bbox_label.setText("-")
        self.class_combo.blockSignals(True)
        self.class_combo.setCurrentIndex(-1)
        self.class_combo.blockSignals(False)

    def sync_list_selection(self, selected_ids: set) -> None:
        self.annotation_list.blockSignals(True)
        try:
            for i in range(self.annotation_list.count()):
                item = self.annotation_list.item(i)
                ann = item.data(Qt.UserRole)
                item.setSelected(ann is not None and ann.id in selected_ids)
        finally:
            self.annotation_list.blockSignals(False)

    def update_split_stats(self, train: int, val: int, test: int) -> None:
        if train < 0:
            self._split_train_label.setText("Train: 0")
            self._split_val_label.setText("Val: 0")
            self._split_test_label.setText("Test: 0")
        else:
            self._split_train_label.setText(f"Train: {train}")
            self._split_val_label.setText(f"Val: {val}")
            self._split_test_label.setText(f"Test: {test}")

    def clear(self) -> None:
        self.file_label.setText("-")
        self.split_label.setText("-")
        self.size_label.setText("-")
        self.count_label.setText("0")
        self._image_size_str = "—"
        self._ann_count = 0
        self.meta_label.setText(
            tr("inspector.meta_line", size=self._image_size_str, count=self._ann_count)
        )
        self.annotation_list.clear()
        self._ann_stack.setCurrentIndex(0)
        self.set_selected_annotation(None)

    # ==================== List Interactions ====================

    def _on_list_item_clicked(self, item: QListWidgetItem) -> None:
        ann = item.data(Qt.UserRole)
        if not ann:
            return
        modifiers = QApplication.keyboardModifiers()
        if modifiers & (Qt.ShiftModifier | Qt.ControlModifier):
            self._emit_multi_selection()
        else:
            self.annotation_selected.emit(ann)

    def _on_list_item_double_clicked(self, item: QListWidgetItem) -> None:
        item.setSelected(not item.isSelected())
        self._emit_multi_selection()

    def _on_list_selection_changed(self) -> None:
        items = self.annotation_list.selectedItems()
        if items:
            ann = items[-1].data(Qt.UserRole)
            if ann:
                self.set_selected_annotation(ann)
        else:
            self.set_selected_annotation(None)

    def _on_list_context_menu(self, pos) -> None:
        item = self.annotation_list.itemAt(pos)
        if item is None:
            return
        ann = item.data(Qt.UserRole)
        if ann is None:
            return

        menu = QMenu(self)
        if self._class_names:
            cls_menu = menu.addMenu(tr("inspector.menu_change_class"))
            for cid, cname in sorted(self._class_names.items()):
                act = cls_menu.addAction(make_color_dot_icon(class_color_rgb(cid), 8), cname)
                act.setCheckable(True)
                act.setChecked(cid == ann.class_id)
                act.triggered.connect(
                    lambda _c=False, aid=ann.id, target_cid=cid: self.class_changed.emit(aid, target_cid)
                )
        vis_label = (
            tr("inspector.menu_hide_ann")
            if getattr(ann, "visible", True)
            else tr("inspector.menu_show_ann")
        )
        menu.addAction(
            vis_label,
            lambda: self.visibility_toggled.emit(ann.id, not getattr(ann, "visible", True)),
        )
        menu.addSeparator()
        menu.addAction(tr("inspector.menu_delete_ann"), self._on_delete_clicked)
        menu.exec(self.annotation_list.mapToGlobal(pos))

    def _on_class_changed(self, index: int) -> None:
        if self._current_annotation is None or index < 0:
            return
        new_class_id = self.class_combo.itemData(index)
        if new_class_id is not None and new_class_id != self._current_annotation.class_id:
            self._current_annotation.class_id = new_class_id
            self.class_changed.emit(self._current_annotation.id, new_class_id)

    def _on_select_all(self) -> None:
        self.select_all_requested.emit()

    def _on_invert(self) -> None:
        self.invert_selection_requested.emit()

    def _on_delete_clicked(self) -> None:
        selected_items = self.annotation_list.selectedItems()
        if selected_items:
            ids = {item.data(Qt.UserRole).id for item in selected_items if item.data(Qt.UserRole)}
            if ids:
                self.batch_delete_requested.emit(ids)
            self.annotation_list.clearSelection()
        elif self._current_annotation is not None:
            self.annotation_deleted.emit(self._current_annotation.id)
        self.set_selected_annotation(None)

    def _emit_multi_selection(self) -> None:
        ids = {
            item.data(Qt.UserRole).id
            for item in self.annotation_list.selectedItems()
            if item.data(Qt.UserRole)
        }
        self.multi_selection_changed.emit(ids)
