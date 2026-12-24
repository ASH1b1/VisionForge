"""Left panel: thumbnail frame explorer (62%) and class manager (38%)."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from PySide6.QtCore import QModelIndex, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImageReader,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..i18n import tr
from ..styles.theme_tokens import (
    ACCENT_CINNABAR,
    ACCENT_CINNABAR_TINT,
    ACCENT_JADE,
    ACCENT_JADE_TINT,
    BADGE_TEST_TINT,
    BG_CARD,
    BG_PAPER,
    BG_PAPER_ACTIVE,
    BG_PAPER_HOVER,
    BORDER_HAIRLINE,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    class_color_rgb,
)
from ..utils.ui_icons import make_color_dot_icon, make_icon

ROLE_FRAME_INDEX = Qt.UserRole
ROLE_FILE_PATH = Qt.UserRole + 1
ROLE_SPLIT_NAME = Qt.UserRole + 2


class _ThumbnailCache:
    """Bounded LRU thumbnail loader using QImageReader scaled decode."""

    def __init__(self, max_items: int = 256):
        self._max_items = max_items
        self._cache: OrderedDict[str, QPixmap] = OrderedDict()

    def get(self, path: Path, width: int = 36, height: int = 26) -> Optional[QPixmap]:
        key = str(path)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        if not path.is_file():
            return None

        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        orig = reader.size()
        target_w, target_h = width * 2, height * 2
        if orig.isValid() and orig.width() > 0 and orig.height() > 0:
            scaled = orig.scaled(target_w, target_h, Qt.KeepAspectRatioByExpanding)
            reader.setScaledSize(scaled)
        img = reader.read()
        if img.isNull():
            return None

        pm = QPixmap.fromImage(img)
        # Center crop to exact 2x aspect ratio
        if pm.width() > target_w or pm.height() > target_h:
            x = max(0, (pm.width() - target_w) // 2)
            y = max(0, (pm.height() - target_h) // 2)
            pm = pm.copy(x, y, min(target_w, pm.width()), min(target_h, pm.height()))
        pm.setDevicePixelRatio(2.0)

        self._cache[key] = pm
        while len(self._cache) > self._max_items:
            self._cache.popitem(last=False)
        return pm

    def clear(self) -> None:
        self._cache.clear()


class _ExplorerFileDelegate(QStyledItemDelegate):
    """Paints thumbnail + elided filename + Train/Val/Test split seal."""

    def __init__(self, thumb_getter: Callable[[Path], Optional[QPixmap]], parent=None):
        super().__init__(parent)
        self._thumb_getter = thumb_getter

    def sizeHint(self, option, index: QModelIndex) -> QSize:
        return QSize(option.rect.width(), 40)

    def paint(self, painter: QPainter, option, index: QModelIndex) -> None:
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)

        rect = option.rect.adjusted(4, 2, -4, -2)
        is_selected = bool(option.state & QStyle.State_Selected)
        is_hovered = bool(option.state & QStyle.State_MouseOver)

        if is_selected:
            painter.setBrush(QBrush(QColor(BG_PAPER_ACTIVE)))
            painter.setPen(QPen(QColor(BORDER_HAIRLINE), 1))
            painter.drawRoundedRect(QRectF(rect), 6.0, 6.0)
        elif is_hovered:
            painter.setBrush(QBrush(QColor(BG_PAPER_HOVER)))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(QRectF(rect), 6.0, 6.0)

        # Thumbnail (34x24)
        thumb_w, thumb_h = 34, 24
        thumb_x = rect.left() + 6
        thumb_y = rect.top() + (rect.height() - thumb_h) // 2
        thumb_rect = QRectF(thumb_x, thumb_y, thumb_w, thumb_h)

        file_path = index.data(ROLE_FILE_PATH)
        pm = self._thumb_getter(file_path) if isinstance(file_path, Path) else None
        if pm is not None and not pm.isNull():
            clip = QPainterPath()
            clip.addRoundedRect(thumb_rect, 4.0, 4.0)
            painter.save()
            painter.setClipPath(clip)
            painter.drawPixmap(thumb_rect.toRect(), pm)
            painter.restore()
            painter.setPen(QPen(QColor(BORDER_HAIRLINE), 0.8))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(thumb_rect, 4.0, 4.0)
        else:
            painter.setBrush(QBrush(QColor(BG_CARD)))
            painter.setPen(QPen(QColor(BORDER_HAIRLINE), 1))
            painter.drawRoundedRect(thumb_rect, 4.0, 4.0)

        # Split badge (right aligned)
        split_name = (index.data(ROLE_SPLIT_NAME) or "").strip().lower()
        badge_space = 0
        if split_name in ("train", "val", "test"):
            badge_text = split_name.capitalize()
            badge_font = QFont("Segoe UI", 8)
            badge_font.setBold(True)
            painter.setFont(badge_font)
            fm = painter.fontMetrics()
            bw = fm.horizontalAdvance(badge_text) + 12
            bh = 18
            bx = rect.right() - bw - 6
            by = rect.top() + (rect.height() - bh) // 2
            badge_rect = QRectF(bx, by, bw, bh)

            if split_name == "train":
                bg, fg = ACCENT_JADE_TINT, ACCENT_JADE
            elif split_name == "val":
                bg, fg = ACCENT_CINNABAR_TINT, ACCENT_CINNABAR
            else:
                bg, fg = BADGE_TEST_TINT, INK_SECONDARY

            painter.setBrush(QBrush(QColor(bg)))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(badge_rect, 4.0, 4.0)
            painter.setPen(QColor(fg))
            painter.drawText(badge_rect, Qt.AlignCenter, badge_text)
            badge_space = bw + 10

        # Filename (middle elided)
        name = index.data(Qt.DisplayRole) or ""
        text_left = int(thumb_rect.right()) + 8
        text_right = rect.right() - 6 - badge_space
        text_rect = QRect(text_left, rect.top(), max(20, text_right - text_left), rect.height())

        text_font = QFont("Segoe UI", 9)
        text_font.setWeight(QFont.DemiBold if is_selected else QFont.Normal)
        painter.setFont(text_font)
        painter.setPen(QColor(INK_PRIMARY if is_selected else INK_SECONDARY))
        elided = painter.fontMetrics().elidedText(name, Qt.ElideMiddle, text_rect.width())
        painter.drawText(text_rect, Qt.AlignVCenter | Qt.AlignLeft, elided)

        painter.restore()


class ExplorerPanel(QWidget):
    """左侧面板 - 缩略图资源管理器 (62%) 与类别管理 (38%)"""

    file_selected = Signal(object)       # Path
    frame_selected = Signal(int)         # frame_index
    class_toggled = Signal(int, bool)    # class_id, visible
    tool_selected = Signal(str)          # tool_name (kept for API compatibility)
    class_added = Signal(str)            # class_name
    class_renamed = Signal(int, str)     # class_id, new_name
    class_deleted = Signal(int)          # class_id
    class_selected = Signal(int)         # class_id
    dataset_add_requested = Signal()
    dataset_delete_requested = Signal(list)  # sorted list[int] of frame indices
    dataset_undo_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("explorerPanel")
        self.setMinimumWidth(200)
        self.setMaximumWidth(360)
        self._class_names: Dict[int, str] = {}
        self._next_class_id = 0
        self._selected_class_id: Optional[int] = None
        self._selected_tool: str = "select"
        self._thumb_cache = _ThumbnailCache(max_items=256)
        self._all_files: List[Path] = []
        self._split_map: Dict[int, str] = {}
        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self) -> None:
        self.setStyleSheet(
            f"""
            QWidget#explorerPanel {{
                background-color: {BG_PAPER};
                border-right: 1px solid {BORDER_HAIRLINE};
            }}
            QLabel#sectionTitle {{
                color: {INK_PRIMARY};
                font-size: 13px;
                font-weight: 600;
                background: transparent;
            }}
            QLabel#emptyHint {{
                color: {INK_MUTED};
                font-size: 12px;
                background: transparent;
            }}
            QToolButton#sectionAddBtn {{
                background: transparent;
                border: 1px solid transparent;
                border-radius: 5px;
                padding: 2px;
            }}
            QToolButton#sectionAddBtn:hover {{
                background-color: {BG_PAPER_HOVER};
                border-color: {BORDER_HAIRLINE};
            }}
            """
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        splitter = QSplitter(Qt.Vertical, self)
        splitter.setHandleWidth(1)
        splitter.setChildrenCollapsible(False)

        # ==================== Top: Explorer (62%) ====================
        top_box = QWidget(splitter)
        top_layout = QVBoxLayout(top_box)
        top_layout.setContentsMargins(10, 10, 10, 8)
        top_layout.setSpacing(6)

        self._explorer_header = QLabel(tr("explorer.title"), top_box)
        self._explorer_header.setObjectName("sectionTitle")
        top_layout.addWidget(self._explorer_header)

        self._file_stack = QStackedWidget(top_box)

        # Empty file state
        file_empty = QWidget(self._file_stack)
        fe_layout = QVBoxLayout(file_empty)
        fe_layout.setAlignment(Qt.AlignCenter)
        fe_layout.setSpacing(8)
        fe_icon = QLabel(file_empty)
        fe_icon.setPixmap(make_icon("folder_empty", INK_MUTED, 30).pixmap(30, 30))
        fe_icon.setAlignment(Qt.AlignCenter)
        fe_icon.setStyleSheet("background: transparent;")
        self._file_empty_label = QLabel(tr("explorer.empty_images"), file_empty)
        self._file_empty_label.setObjectName("emptyHint")
        self._file_empty_label.setAlignment(Qt.AlignCenter)
        fe_layout.addWidget(fe_icon)
        fe_layout.addWidget(self._file_empty_label)
        self._file_stack.addWidget(file_empty)

        # File thumbnail list
        self.file_list = QListWidget(self._file_stack)
        self.file_list.setSelectionMode(QListWidget.ExtendedSelection)
        self.file_list.setMouseTracking(True)
        self.file_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.file_list.setItemDelegate(
            _ExplorerFileDelegate(self._thumb_cache.get, self.file_list)
        )
        self._file_stack.addWidget(self.file_list)

        top_layout.addWidget(self._file_stack, stretch=1)

        # Dataset Add / Delete / Undo buttons
        dataset_action_row = QHBoxLayout()
        dataset_action_row.setContentsMargins(0, 2, 0, 0)
        dataset_action_row.setSpacing(6)
        self.add_dataset_btn = QPushButton(tr("explorer.dataset_add"), top_box)
        self.add_dataset_btn.setToolTip(tr("explorer.dataset_add_tip"))
        self.delete_dataset_btn = QPushButton(tr("explorer.dataset_delete"), top_box)
        self.delete_dataset_btn.setToolTip(tr("explorer.dataset_delete_tip"))
        self.undo_dataset_btn = QPushButton(tr("explorer.dataset_undo"), top_box)
        self.undo_dataset_btn.setToolTip(tr("explorer.dataset_undo_tip"))
        for btn in (self.add_dataset_btn, self.delete_dataset_btn, self.undo_dataset_btn):
            btn.setProperty("role", "secondary")
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            btn.setFixedHeight(28)
            btn.setStyleSheet("padding: 3px 6px;")
            btn.setCursor(Qt.PointingHandCursor)
            dataset_action_row.addWidget(btn)
        self.delete_dataset_btn.setEnabled(False)
        self.undo_dataset_btn.setEnabled(False)
        top_layout.addLayout(dataset_action_row)

        splitter.addWidget(top_box)

        # ==================== Bottom: Classes (38%) ====================
        bottom_box = QWidget(splitter)
        bottom_layout = QVBoxLayout(bottom_box)
        bottom_layout.setContentsMargins(10, 10, 10, 10)
        bottom_layout.setSpacing(6)

        class_header_row = QHBoxLayout()
        class_header_row.setContentsMargins(0, 0, 0, 0)
        self._class_title = QLabel(tr("explorer.classes_title"), bottom_box)
        self._class_title.setObjectName("sectionTitle")
        class_header_row.addWidget(self._class_title)
        class_header_row.addStretch(1)

        self.add_class_btn = QToolButton(bottom_box)
        self.add_class_btn.setObjectName("sectionAddBtn")
        self.add_class_btn.setIcon(make_icon("add_plus", INK_SECONDARY, 15))
        self.add_class_btn.setIconSize(QSize(15, 15))
        self.add_class_btn.setFixedSize(24, 24)
        self.add_class_btn.setCursor(Qt.PointingHandCursor)
        self.add_class_btn.setToolTip(tr("explorer.add_class_tip"))
        class_header_row.addWidget(self.add_class_btn)
        bottom_layout.addLayout(class_header_row)

        self._class_stack = QStackedWidget(bottom_box)

        class_empty = QWidget(self._class_stack)
        ce_layout = QVBoxLayout(class_empty)
        ce_layout.setAlignment(Qt.AlignCenter)
        self._class_empty_label = QLabel(tr("explorer.empty_classes"), class_empty)
        self._class_empty_label.setObjectName("emptyHint")
        self._class_empty_label.setAlignment(Qt.AlignCenter)
        ce_layout.addWidget(self._class_empty_label)
        self._class_stack.addWidget(class_empty)

        self.class_list = QListWidget(self._class_stack)
        self.class_list.setSelectionMode(QListWidget.SingleSelection)
        self.class_list.setIconSize(QSize(14, 14))
        self.class_list.setStyleSheet(
            f"""
            QListWidget::item {{
                padding: 5px 8px;
                border-radius: 5px;
                color: {INK_PRIMARY};
            }}
            QListWidget::item:selected {{
                background-color: {BG_PAPER_ACTIVE};
                color: {INK_PRIMARY};
                font-weight: 600;
            }}
            """
        )
        self._class_stack.addWidget(self.class_list)
        bottom_layout.addWidget(self._class_stack, stretch=1)

        # Keep subtle status label attribute for any caller inspecting it
        self.current_class_label = QLabel(tr("explorer.current_class_none"), bottom_box)
        self.current_class_label.setVisible(False)
        bottom_layout.addWidget(self.current_class_label)

        splitter.addWidget(bottom_box)
        splitter.setSizes([528, 324])  # 62% / 38% ratio
        outer.addWidget(splitter)

    def _connect_signals(self) -> None:
        self.add_class_btn.clicked.connect(self._add_class)
        self.class_list.itemSelectionChanged.connect(self._on_class_selection_changed)
        self.class_list.itemClicked.connect(self._on_class_item_clicked)
        self.class_list.itemChanged.connect(self._on_class_item_changed)
        self.file_list.itemClicked.connect(self._on_file_item_clicked)
        self.file_list.itemSelectionChanged.connect(self._sync_dataset_action_buttons)
        self.add_dataset_btn.clicked.connect(self.dataset_add_requested.emit)
        self.delete_dataset_btn.clicked.connect(self._on_delete_dataset_clicked)
        self.undo_dataset_btn.clicked.connect(self.dataset_undo_requested.emit)

    # ==================== File Explorer Management ====================

    def set_files(
        self,
        files: List[Path],
        split_map: Optional[Dict[int, str]] = None,
        frame_annotations: Optional[Dict[int, Any]] = None,
        filter_mode: str = "all",
        low_conf_threshold: float = 0.5,
    ) -> None:
        self._all_files = list(files)
        self._split_map = dict(split_map or {})
        self.file_list.blockSignals(True)
        self.file_list.clear()

        if not files:
            self._file_stack.setCurrentIndex(0)
            self.file_list.blockSignals(False)
            self._sync_dataset_action_buttons()
            return

        self._file_stack.setCurrentIndex(1)
        anns_map = frame_annotations or {}

        for idx, file_path in enumerate(files):
            frame_anns = anns_map.get(idx, [])
            if filter_mode == "unannotated" and len(frame_anns) > 0:
                continue
            if filter_mode == "low_conf":
                has_low = any(
                    float(
                        a.get("confidence", 1.0)
                        if isinstance(a, dict)
                        else getattr(a, "confidence", 1.0)
                    )
                    < low_conf_threshold
                    for a in frame_anns
                )
                if not has_low:
                    continue

            item = QListWidgetItem(file_path.name)
            item.setData(ROLE_FRAME_INDEX, idx)
            item.setData(ROLE_FILE_PATH, file_path)
            item.setData(ROLE_SPLIT_NAME, self._split_map.get(idx, ""))
            item.setToolTip(file_path.name)
            self.file_list.addItem(item)

        self.file_list.blockSignals(False)
        self._sync_dataset_action_buttons()

    def set_current_frame(self, frame_index: int) -> None:
        self.file_list.blockSignals(True)
        try:
            for row in range(self.file_list.count()):
                item = self.file_list.item(row)
                if item.data(ROLE_FRAME_INDEX) == frame_index:
                    self.file_list.setCurrentItem(item)
                    self.file_list.scrollToItem(item)
                    return
            self.file_list.clearSelection()
        finally:
            self.file_list.blockSignals(False)
            self._sync_dataset_action_buttons()

    def clear_files(self) -> None:
        self._all_files = []
        self._split_map = {}
        self._thumb_cache.clear()
        self.file_list.clear()
        self._file_stack.setCurrentIndex(0)
        self._sync_dataset_action_buttons()

    def get_selected_frame_indices(self) -> List[int]:
        indices = set()
        for item in self.file_list.selectedItems():
            frame_idx = item.data(ROLE_FRAME_INDEX)
            if frame_idx is not None:
                indices.add(int(frame_idx))
        return sorted(indices)

    def _sync_dataset_action_buttons(self) -> None:
        self.delete_dataset_btn.setEnabled(bool(self.get_selected_frame_indices()))

    def _on_delete_dataset_clicked(self) -> None:
        indices = self.get_selected_frame_indices()
        if indices:
            self.dataset_delete_requested.emit(indices)

    def set_dataset_undo_enabled(self, enabled: bool) -> None:
        self.undo_dataset_btn.setEnabled(bool(enabled))

    def _on_file_item_clicked(self, item: QListWidgetItem) -> None:
        frame_idx = item.data(ROLE_FRAME_INDEX)
        file_path = item.data(ROLE_FILE_PATH)
        if file_path is not None:
            self.file_selected.emit(file_path)
        if frame_idx is not None:
            self.frame_selected.emit(int(frame_idx))

    # ==================== Class Management ====================

    def set_classes(self, class_names: dict) -> None:
        self._class_names = class_names.copy()
        self._refresh_class_list()
        if class_names:
            self._next_class_id = max(class_names.keys()) + 1
        else:
            self._next_class_id = 0

    def get_classes(self) -> dict:
        return self._class_names.copy()

    def add_class(self, name: str, class_id: int = None) -> int:
        if class_id is None:
            class_id = self._next_class_id
            self._next_class_id += 1
        self._class_names[class_id] = name
        self._refresh_class_list()
        return class_id

    def remove_class(self, class_id: int) -> None:
        if class_id in self._class_names:
            del self._class_names[class_id]
            self._refresh_class_list()

    def rename_class(self, class_id: int, new_name: str) -> None:
        if class_id in self._class_names:
            self._class_names[class_id] = new_name
            self._refresh_class_list()

    def set_selected_class(self, class_id: int) -> None:
        self._selected_class_id = class_id
        for i in range(self.class_list.count()):
            item = self.class_list.item(i)
            if item.data(Qt.UserRole) == class_id:
                self.class_list.setCurrentItem(item)
                break
        if class_id is not None and class_id in self._class_names:
            self.current_class_label.setText(tr("explorer.current_class", name=self._class_names[class_id]))
        else:
            self.current_class_label.setText(tr("explorer.current_class_none"))

    def retranslate_ui(self) -> None:
        self._explorer_header.setText(tr("explorer.title"))
        self._file_empty_label.setText(tr("explorer.empty_images"))
        self.add_dataset_btn.setText(tr("explorer.dataset_add"))
        self.add_dataset_btn.setToolTip(tr("explorer.dataset_add_tip"))
        self.delete_dataset_btn.setText(tr("explorer.dataset_delete"))
        self.delete_dataset_btn.setToolTip(tr("explorer.dataset_delete_tip"))
        self.undo_dataset_btn.setText(tr("explorer.dataset_undo"))
        self.undo_dataset_btn.setToolTip(tr("explorer.dataset_undo_tip"))
        self._class_title.setText(tr("explorer.classes_title"))
        self.add_class_btn.setToolTip(tr("explorer.add_class_tip"))
        self._class_empty_label.setText(tr("explorer.empty_classes"))
        if self._selected_class_id is not None and self._selected_class_id in self._class_names:
            self.current_class_label.setText(
                tr("explorer.current_class", name=self._class_names[self._selected_class_id])
            )
        else:
            self.current_class_label.setText(tr("explorer.current_class_none"))

    def get_selected_class_id(self) -> Optional[int]:
        return self._selected_class_id

    def set_selected_tool(self, tool_name: str) -> None:
        """Compatibility hook for tool sync (includes select/rectangle/polygon/eraser/sam_click)."""
        self._selected_tool = tool_name

    def update_history(self, history: list, current_index: int) -> None:
        """Compatibility no-op: history moved to TopBar undo/redo buttons."""
        _ = history, current_index

    def _refresh_class_list(self) -> None:
        self.class_list.blockSignals(True)
        try:
            self.class_list.clear()
            if not self._class_names:
                self._class_stack.setCurrentIndex(0)
                return
            self._class_stack.setCurrentIndex(1)
            for class_id, name in sorted(self._class_names.items()):
                item = QListWidgetItem(make_color_dot_icon(class_color_rgb(class_id), 9), name)
                item.setData(Qt.UserRole, class_id)
                item.setFlags(item.flags() | Qt.ItemIsEditable)
                self.class_list.addItem(item)
                if class_id == self._selected_class_id:
                    self.class_list.setCurrentItem(item)
        finally:
            self.class_list.blockSignals(False)

    def _add_class(self) -> None:
        class_name, ok = QInputDialog.getText(
            self,
            tr("explorer.add_class_title"),
            tr("explorer.add_class_prompt"),
            text=f"class_{self._next_class_id}",
        )
        if ok and class_name.strip():
            class_id = self.add_class(class_name.strip())
            self.set_selected_class(class_id)
            self.class_added.emit(class_name.strip())

    def _remove_class(self) -> None:
        current_item = self.class_list.currentItem()
        if current_item is None:
            QMessageBox.information(self, tr("common.tip"), tr("explorer.select_class_delete"))
            return

        class_id = current_item.data(Qt.UserRole)
        class_name = self._class_names.get(class_id, tr("common.unknown"))
        reply = QMessageBox.question(
            self,
            tr("explorer.confirm_delete_title"),
            tr("explorer.confirm_delete_msg", name=class_name),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self.remove_class(class_id)
            self.class_deleted.emit(class_id)
            if self._selected_class_id == class_id:
                self._selected_class_id = None
                self.current_class_label.setText(tr("explorer.current_class_none"))

    def _rename_class(self) -> None:
        current_item = self.class_list.currentItem()
        if current_item is None:
            QMessageBox.information(self, tr("common.tip"), tr("explorer.select_class_rename"))
            return

        class_id = current_item.data(Qt.UserRole)
        old_name = self._class_names.get(class_id, tr("common.unknown"))
        new_name, ok = QInputDialog.getText(
            self,
            tr("explorer.rename_class_title"),
            tr("explorer.rename_class_prompt"),
            text=old_name,
        )
        if ok and new_name.strip() and new_name.strip() != old_name:
            self.rename_class(class_id, new_name.strip())
            self.class_renamed.emit(class_id, new_name.strip())

    def _on_class_selection_changed(self) -> None:
        current_item = self.class_list.currentItem()
        if current_item:
            class_id = current_item.data(Qt.UserRole)
            self._selected_class_id = class_id
            self.class_selected.emit(class_id)
            if class_id in self._class_names:
                self.current_class_label.setText(tr("explorer.current_class", name=self._class_names[class_id]))
        else:
            self._selected_class_id = None
            self.current_class_label.setText(tr("explorer.current_class_none"))

    def _on_class_item_clicked(self, item: QListWidgetItem) -> None:
        class_id = item.data(Qt.UserRole)
        self._selected_class_id = class_id
        self.class_selected.emit(class_id)

    def _on_class_item_changed(self, item: QListWidgetItem) -> None:
        class_id = item.data(Qt.UserRole)
        new_name = item.text().strip()
        if new_name and class_id in self._class_names:
            old_name = self._class_names[class_id]
            if new_name != old_name:
                self._class_names[class_id] = new_name
                self.class_renamed.emit(class_id, new_name)
        elif class_id in self._class_names:
            item.setText(self._class_names[class_id])

    # ==================== Context Menu ====================

    def contextMenuEvent(self, event) -> None:
        pos_in_files = self.file_list.mapFrom(self, event.pos())
        if self.file_list.isVisible() and self.file_list.rect().contains(pos_in_files):
            item = self.file_list.itemAt(pos_in_files)
            if item is not None and not item.isSelected():
                self.file_list.clearSelection()
                item.setSelected(True)
                self.file_list.setCurrentItem(item)
            menu = QMenu(self)
            menu.addAction(tr("explorer.dataset_add"), self.dataset_add_requested.emit)
            del_act = menu.addAction(
                tr("explorer.dataset_delete"), self._on_delete_dataset_clicked
            )
            del_act.setEnabled(bool(self.get_selected_frame_indices()))
            undo_act = menu.addAction(
                tr("explorer.dataset_undo"), self.dataset_undo_requested.emit
            )
            undo_act.setEnabled(self.undo_dataset_btn.isEnabled())
            menu.exec(event.globalPos())
            return

        pos_in_classes = self.class_list.mapFrom(self, event.pos())
        if self.class_list.rect().contains(pos_in_classes):
            item = self.class_list.itemAt(pos_in_classes)
            menu = QMenu(self)
            menu.addAction(tr("explorer.menu_add_class"), self._add_class)
            if item is not None:
                self.class_list.setCurrentItem(item)
                menu.addAction(tr("explorer.menu_rename_class"), self._rename_class)
                menu.addAction(tr("explorer.menu_delete_class"), self._remove_class)
                menu.addSeparator()
                menu.addAction(tr("explorer.menu_set_current"), lambda: self._on_class_item_clicked(item))
            menu.exec(event.globalPos())
