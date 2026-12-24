"""48px unified top bar: save/undo/redo, filter pills, Annotate/Detect switcher, model/GPU, export."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QFont, QFontMetrics
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QMenu,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QWidget,
)

from ..i18n import LANG_EN, LANG_ZH, get_language, normalize_language, tr
from ..styles.theme_tokens import (
    ACCENT_AMBER,
    ACCENT_CINNABAR,
    ACCENT_JADE,
    BG_CARD,
    BG_PAPER,
    BG_PAPER_ACTIVE,
    BG_PAPER_HOVER,
    BORDER_HAIRLINE,
    BORDER_STRONG,
    INK_PRIMARY,
    INK_SECONDARY,
)
from ..utils.ui_icons import make_icon
from .model_load_progress import make_model_load_progress_bar


class TopBar(QFrame):
    """48px workstation header bar."""

    save_requested = Signal()
    undo_requested = Signal()
    redo_requested = Signal()
    filter_changed = Signal(str)  # "all" | "unannotated" | "low_conf"
    mode_changed = Signal(str)    # "annotate" | "detect"
    language_changed = Signal(str)  # "en" | "zh_CN"

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("topBar")
        self.setFixedHeight(48)
        self.setStyleSheet(
            f"""
            QFrame#topBar {{
                background-color: {BG_PAPER};
                border-bottom: 1px solid {BORDER_HAIRLINE};
            }}
            QToolButton#topIconBtn {{
                background: transparent;
                border: 1px solid transparent;
                border-radius: 6px;
                padding: 4px;
            }}
            QToolButton#topIconBtn:hover {{
                background-color: {BG_PAPER_HOVER};
            }}
            QToolButton#topIconBtn[dirty="true"] {{
                border: 1px solid {ACCENT_CINNABAR};
                background-color: #F5E2DE;
            }}
            QFrame#filterPillBox {{
                background-color: {BG_PAPER_HOVER};
                border: 1px solid {BORDER_HAIRLINE};
                border-radius: 7px;
            }}
            QPushButton#filterPillBtn {{
                background: transparent;
                border: none;
                border-radius: 5px;
                padding: 3px 7px;
                color: {INK_SECONDARY};
                font-size: 11.5px;
                font-weight: 500;
            }}
            QPushButton#filterPillBtn:hover {{
                color: {INK_PRIMARY};
            }}
            QPushButton#filterPillBtn:checked {{
                background-color: {BG_CARD};
                color: {INK_PRIMARY};
                font-weight: 600;
            }}
            QPushButton#langToggleBtn {{
                background-color: {BG_PAPER_HOVER};
                border: 1px solid {BORDER_HAIRLINE};
                border-radius: 6px;
                padding: 0px 10px;
                color: {INK_PRIMARY};
                font-size: 11.5px;
                font-weight: 600;
            }}
            QPushButton#langToggleBtn:hover {{
                background-color: {BG_CARD};
                border-color: {BORDER_STRONG};
            }}
            QPushButton#langToggleBtn:pressed {{
                background-color: {BG_PAPER_ACTIVE};
            }}
            QPushButton#modeAnnotateBtn, QPushButton#modeDetectBtn {{
                background: transparent;
                border: none;
                border-bottom: 2px solid transparent;
                border-radius: 0px;
                padding: 0px 14px;
                color: {INK_SECONDARY};
                font-size: 13px;
                font-weight: 500;
            }}
            QPushButton#modeAnnotateBtn:hover, QPushButton#modeDetectBtn:hover {{
                color: {INK_PRIMARY};
            }}
            QPushButton#modeAnnotateBtn:checked, QPushButton#modeDetectBtn:checked {{
                color: {INK_PRIMARY};
                font-weight: 700;
                border-bottom: 2px solid {ACCENT_CINNABAR};
            }}
            """
        )

        self._export_menu: QMenu | None = None
        self._dirty = False
        self._filter_counts = (0, 0, 0)
        self._language = LANG_EN
        self._build_ui()
        self.set_language(get_language())

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 0, 12, 0)
        root.setSpacing(10)

        # ---- Left cluster: Save / Undo / Redo + Filter pills ----
        left_wrap = QWidget(self)
        left_wrap.setStyleSheet("background: transparent;")
        left_layout = QHBoxLayout(left_wrap)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(4)

        self.save_btn = self._make_icon_btn("save", tr("topbar.save_tip"))
        self.save_btn.clicked.connect(self.save_requested.emit)
        self.undo_btn = self._make_icon_btn("undo", tr("topbar.undo_tip"))
        self.undo_btn.clicked.connect(self.undo_requested.emit)
        self.redo_btn = self._make_icon_btn("redo", tr("topbar.redo_tip"))
        self.redo_btn.clicked.connect(self.redo_requested.emit)

        left_layout.addWidget(self.save_btn)
        left_layout.addWidget(self.undo_btn)
        left_layout.addWidget(self.redo_btn)
        left_layout.addSpacing(8)

        pill_box = QFrame(left_wrap)
        pill_box.setObjectName("filterPillBox")
        pill_layout = QHBoxLayout(pill_box)
        pill_layout.setSizeConstraint(QLayout.SetFixedSize)
        pill_layout.setContentsMargins(2, 2, 2, 2)
        pill_layout.setSpacing(2)

        self._filter_group = QButtonGroup(self)
        self._filter_group.setExclusive(True)

        self.filter_all_btn = self._make_filter_btn(tr("topbar.filter_all", count=0), "all", checked=True)
        self.filter_unannotated_btn = self._make_filter_btn(tr("topbar.filter_unannotated", count=0), "unannotated")
        self.filter_low_conf_btn = self._make_filter_btn(tr("topbar.filter_low_conf"), "low_conf")

        for btn in (self.filter_all_btn, self.filter_unannotated_btn, self.filter_low_conf_btn):
            self._filter_group.addButton(btn)
            pill_layout.addWidget(btn)

        left_layout.addWidget(pill_box)
        left_layout.addStretch(1)
        left_wrap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        root.addWidget(left_wrap, stretch=1)

        # ---- Center cluster: Annotate / Detect mode switcher ----
        center_wrap = QWidget(self)
        center_wrap.setStyleSheet("background: transparent;")
        center_layout = QHBoxLayout(center_wrap)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(16)

        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)

        self.mode_annotate_btn = QPushButton(tr("topbar.mode_annotate"), center_wrap)
        self.mode_annotate_btn.setObjectName("modeAnnotateBtn")
        self.mode_annotate_btn.setCheckable(True)
        self.mode_annotate_btn.setChecked(True)
        self.mode_annotate_btn.setFixedHeight(47)
        self.mode_annotate_btn.setCursor(Qt.PointingHandCursor)
        self.mode_annotate_btn.setToolTip(tr("topbar.mode_annotate_tip"))
        self.mode_annotate_btn.clicked.connect(lambda: self.mode_changed.emit("annotate"))

        self.mode_detect_btn = QPushButton(tr("topbar.mode_detect"), center_wrap)
        self.mode_detect_btn.setObjectName("modeDetectBtn")
        self.mode_detect_btn.setCheckable(True)
        self.mode_detect_btn.setFixedHeight(47)
        self.mode_detect_btn.setCursor(Qt.PointingHandCursor)
        self.mode_detect_btn.setToolTip(tr("topbar.mode_detect_tip"))
        self.mode_detect_btn.clicked.connect(lambda: self.mode_changed.emit("detect"))

        self._mode_group.addButton(self.mode_annotate_btn)
        self._mode_group.addButton(self.mode_detect_btn)
        center_layout.addWidget(self.mode_annotate_btn)
        center_layout.addWidget(self.mode_detect_btn)
        root.addWidget(center_wrap, stretch=0)

        # ---- Right cluster: Model summary + progress + GPU dot + Export ----
        right_wrap = QWidget(self)
        right_wrap.setStyleSheet("background: transparent;")
        right_layout = QHBoxLayout(right_wrap)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)
        right_layout.addStretch(1)

        self.model_progress = make_model_load_progress_bar()
        self.model_progress.setMaximumWidth(68)
        self.model_progress.setFixedHeight(10)
        right_layout.addWidget(self.model_progress)

        self.model_label = QLabel("GroundingDINO · SAM3", right_wrap)
        self.model_label.setStyleSheet(
            f"background: transparent; color: {INK_SECONDARY}; font-size: 12px;"
        )
        right_layout.addWidget(self.model_label)

        self.device_label = QLabel("● CPU", right_wrap)
        self.device_label.setStyleSheet(
            f"background: transparent; color: {ACCENT_AMBER}; font-size: 12px; font-weight: 600;"
        )
        right_layout.addWidget(self.device_label)

        # Single one-click EN / 中文 language toggle button
        self.lang_btn = QPushButton(tr("topbar.lang_toggle_en"), right_wrap)
        self.lang_btn.setObjectName("langToggleBtn")
        self.lang_btn.setFixedHeight(30)
        self.lang_btn.setMinimumWidth(82)
        self.lang_btn.setCursor(Qt.PointingHandCursor)
        self.lang_btn.setToolTip(tr("topbar.lang_toggle_to_zh_tip"))
        self.lang_btn.clicked.connect(self._on_lang_toggle_clicked)
        right_layout.addWidget(self.lang_btn)

        self.export_btn = QPushButton(tr("topbar.export"), right_wrap)
        self.export_btn.setProperty("role", "outline-cinnabar")
        self.export_btn.setIcon(make_icon("export", ACCENT_CINNABAR, 14))
        self.export_btn.setIconSize(QSize(14, 14))
        self.export_btn.setFixedHeight(30)
        self.export_btn.setCursor(Qt.PointingHandCursor)
        self.export_btn.setToolTip(tr("topbar.export_tip"))
        self.export_btn.clicked.connect(self._popup_export_menu)
        right_layout.addWidget(self.export_btn)

        right_wrap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        root.addWidget(right_wrap, stretch=1)
        self._sync_mode_button_widths()

    def _make_icon_btn(self, icon_name: str, tooltip: str) -> QToolButton:
        btn = QToolButton(self)
        btn.setObjectName("topIconBtn")
        btn.setIcon(make_icon(icon_name, INK_PRIMARY, 17))
        btn.setIconSize(QSize(17, 17))
        btn.setFixedSize(30, 30)
        btn.setToolTip(tooltip)
        btn.setCursor(Qt.PointingHandCursor)
        return btn

    def _make_filter_btn(self, text: str, mode: str, checked: bool = False) -> QPushButton:
        btn = QPushButton(text, self)
        btn.setObjectName("filterPillBtn")
        btn.setCheckable(True)
        btn.setChecked(checked)
        btn.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        btn.setCursor(Qt.PointingHandCursor)
        btn.clicked.connect(lambda: self.filter_changed.emit(mode))
        return btn

    def _popup_export_menu(self) -> None:
        if self._export_menu is not None:
            pos = self.export_btn.mapToGlobal(self.export_btn.rect().bottomLeft())
            self._export_menu.exec(pos)

    # ==================== Public API ====================

    def set_export_menu(self, menu: QMenu) -> None:
        self._export_menu = menu

    def set_dirty(self, dirty: bool) -> None:
        self._dirty = bool(dirty)
        self.save_btn.setProperty("dirty", "true" if self._dirty else "false")
        self.save_btn.style().unpolish(self.save_btn)
        self.save_btn.style().polish(self.save_btn)
        self.save_btn.setToolTip(tr("topbar.save_dirty_tip") if self._dirty else tr("topbar.save_tip"))

    def set_filter_counts(self, total: int, unannotated: int, low_conf: int = 0) -> None:
        self._filter_counts = (int(total), int(unannotated), int(low_conf))
        self.filter_all_btn.setText(tr("topbar.filter_all", count=total))
        self.filter_unannotated_btn.setText(tr("topbar.filter_unannotated", count=unannotated))
        if low_conf > 0:
            self.filter_low_conf_btn.setText(tr("topbar.filter_low_conf_count", count=low_conf))
        else:
            self.filter_low_conf_btn.setText(tr("topbar.filter_low_conf"))

    def _on_lang_toggle_clicked(self) -> None:
        self.language_changed.emit(LANG_ZH if self._language == LANG_EN else LANG_EN)

    def _sync_mode_button_widths(self) -> None:
        for btn in (self.mode_annotate_btn, self.mode_detect_btn):
            font = QFont(btn.font())
            font.setPixelSize(13)
            font.setBold(True)
            fm = QFontMetrics(font)
            btn.setMinimumWidth(fm.horizontalAdvance(btn.text()) + 32)
            btn.updateGeometry()

    def set_language(self, lang: str) -> None:
        self._language = normalize_language(lang)
        if self._language == LANG_ZH:
            self.lang_btn.setText(tr("topbar.lang_toggle_zh"))
            self.lang_btn.setToolTip(tr("topbar.lang_toggle_to_en_tip"))
        else:
            self.lang_btn.setText(tr("topbar.lang_toggle_en"))
            self.lang_btn.setToolTip(tr("topbar.lang_toggle_to_zh_tip"))

    def retranslate_ui(self) -> None:
        self.save_btn.setToolTip(tr("topbar.save_dirty_tip") if self._dirty else tr("topbar.save_tip"))
        self.undo_btn.setToolTip(tr("topbar.undo_tip"))
        self.redo_btn.setToolTip(tr("topbar.redo_tip"))
        total, unannotated, low_conf = self._filter_counts
        self.set_filter_counts(total, unannotated, low_conf)
        self.mode_annotate_btn.setText(tr("topbar.mode_annotate"))
        self.mode_annotate_btn.setToolTip(tr("topbar.mode_annotate_tip"))
        self.mode_detect_btn.setText(tr("topbar.mode_detect"))
        self.mode_detect_btn.setToolTip(tr("topbar.mode_detect_tip"))
        self._sync_mode_button_widths()
        self.export_btn.setText(tr("topbar.export"))
        self.export_btn.setToolTip(tr("topbar.export_tip"))
        self.set_language(get_language())

    def set_model_summary(self, text: str) -> None:
        self.model_label.setText(text)

    def set_model_loading_active(self, active: bool) -> None:
        self.model_progress.setVisible(bool(active))
        if active:
            self.model_label.setStyleSheet(
                f"background-color: #F5E2DE; color: {ACCENT_CINNABAR}; "
                f"border: 1px solid #E5BEB7; border-radius: 5px; "
                f"padding: 2px 8px; font-size: 12px; font-weight: 700;"
            )
        else:
            self.model_label.setStyleSheet(
                f"background: transparent; color: {INK_SECONDARY}; font-size: 12px;"
            )

    def set_device(self, device: str) -> None:
        is_gpu = device.strip().lower() in ("cuda", "gpu")
        if is_gpu:
            self.device_label.setText("● GPU")
            self.device_label.setStyleSheet(
                f"background: transparent; color: {ACCENT_JADE}; font-size: 12px; font-weight: 600;"
            )
        else:
            self.device_label.setText("● CPU")
            self.device_label.setStyleSheet(
                f"background: transparent; color: {ACCENT_AMBER}; font-size: 12px; font-weight: 600;"
            )

    def set_mode_checked(self, is_detect: bool) -> None:
        self.mode_annotate_btn.setChecked(not is_detect)
        self.mode_detect_btn.setChecked(is_detect)
        self._sync_mode_button_widths()

    def set_mode_switcher_visible(self, visible: bool) -> None:
        self.mode_annotate_btn.setVisible(visible)
        self.mode_detect_btn.setVisible(visible)
