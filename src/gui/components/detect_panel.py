"""Detect results side panel — editorial warm-paper list, score filter, and actions."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..i18n import tr
from ..styles.theme_tokens import (
    BG_CARD,
    BG_PAPER,
    BG_PAPER_ACTIVE,
    BORDER_HAIRLINE,
    FONT_MONO,
    FONT_SERIF,
    INK_PRIMARY,
    INK_SECONDARY,
)


class DetectPanel(QWidget):
    """Right-side panel for Detect mode results."""

    score_filter_changed = Signal(float)
    run_detect_requested = Signal()
    clear_requested = Signal()
    export_json_requested = Signal()
    export_csv_requested = Signal()
    export_overlay_requested = Signal()
    convert_to_annotations_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("detectPanel")
        self.setMinimumWidth(255)
        self.setMaximumWidth(390)
        self._result_count = 0
        self.setStyleSheet(
            f"""
            QWidget#detectPanel {{
                background-color: {BG_PAPER};
                border-left: 1px solid {BORDER_HAIRLINE};
            }}
            QLabel#detectBrand {{
                font-family: {FONT_SERIF};
                font-size: 24px;
                font-weight: 700;
                color: {INK_PRIMARY};
                background: transparent;
            }}
            QFrame#detectCard {{
                background-color: {BG_CARD};
                border: 1px solid {BORDER_HAIRLINE};
                border-radius: 8px;
            }}
            QFrame#detectHairline {{
                background-color: {BORDER_HAIRLINE};
                max-height: 1px;
                min-height: 1px;
                border: none;
            }}
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        brand = QLabel("VisionForge", self)
        brand.setObjectName("detectBrand")
        layout.addWidget(brand)

        self._title_label = QLabel(tr("detect_panel.title"), self)
        self._title_label.setObjectName("detectPanelTitle")
        self._title_label.setStyleSheet(f"color: {INK_PRIMARY}; font-size: 13px; font-weight: 600; background: transparent;")
        layout.addWidget(self._title_label)

        self._hint_label = QLabel(tr("detect_panel.hint"), self)
        self._hint_label.setWordWrap(True)
        self._hint_label.setStyleSheet(f"color: {INK_SECONDARY}; font-size: 11.5px; background: transparent;")
        layout.addWidget(self._hint_label)

        line = QFrame(self)
        line.setObjectName("detectHairline")
        line.setFrameShape(QFrame.HLine)
        layout.addWidget(line)

        filter_card = QFrame(self)
        filter_card.setObjectName("detectCard")
        filter_layout = QVBoxLayout(filter_card)
        filter_layout.setContentsMargins(10, 8, 10, 8)
        filter_layout.setSpacing(6)

        self._score_label = QLabel(tr("detect_panel.score_filter", val=0.0), filter_card)
        self._score_label.setStyleSheet(
            f"background: transparent; color: {INK_PRIMARY}; font-family: {FONT_MONO}; font-size: 11.5px;"
        )
        self._score_slider = QSlider(Qt.Horizontal, filter_card)
        self._score_slider.setRange(0, 100)
        self._score_slider.setValue(0)
        self._score_slider.setCursor(Qt.PointingHandCursor)
        self._score_slider.valueChanged.connect(self._on_slider)
        filter_layout.addWidget(self._score_label)
        filter_layout.addWidget(self._score_slider)
        layout.addWidget(filter_card)

        self._list = QListWidget(self)
        self._list.setStyleSheet(
            f"""
            QListWidget {{
                background-color: {BG_CARD};
                border: 1px solid {BORDER_HAIRLINE};
                border-radius: 8px;
                padding: 4px;
            }}
            QListWidget::item {{
                padding: 5px 8px;
                border-radius: 4px;
                font-family: {FONT_MONO};
                font-size: 11.5px;
            }}
            QListWidget::item:selected {{
                background-color: {BG_PAPER_ACTIVE};
                color: {INK_PRIMARY};
            }}
            """
        )
        layout.addWidget(self._list, stretch=1)

        self._count_label = QLabel(tr("detect_panel.visible_count", count=0), self)
        self._count_label.setStyleSheet(
            f"color: {INK_SECONDARY}; font-size: 11.5px; background: transparent;"
        )
        layout.addWidget(self._count_label)

        self._run_btn = QPushButton(tr("detect_panel.run_btn"), self)
        self._run_btn.setProperty("role", "primary")
        self._run_btn.setFixedHeight(32)
        self._run_btn.setCursor(Qt.PointingHandCursor)
        self._run_btn.clicked.connect(self.run_detect_requested.emit)
        layout.addWidget(self._run_btn)

        self._convert_btn = QPushButton(tr("detect_panel.convert_btn"), self)
        self._convert_btn.setObjectName("detectConvertBtn")
        self._convert_btn.setProperty("role", "accent-jade")
        self._convert_btn.setFixedHeight(32)
        self._convert_btn.setCursor(Qt.PointingHandCursor)
        self._convert_btn.clicked.connect(self.convert_to_annotations_requested.emit)
        layout.addWidget(self._convert_btn)

        export_row = QHBoxLayout()
        export_row.setSpacing(6)
        self._json_btn = QPushButton(tr("detect_panel.json_btn"), self)
        self._json_btn.setToolTip(tr("detect_panel.json_tip"))
        self._json_btn.clicked.connect(self.export_json_requested.emit)
        self._csv_btn = QPushButton(tr("detect_panel.csv_btn"), self)
        self._csv_btn.setToolTip(tr("detect_panel.csv_tip"))
        self._csv_btn.clicked.connect(self.export_csv_requested.emit)
        self._overlay_btn = QPushButton(tr("detect_panel.overlay_btn"), self)
        self._overlay_btn.setToolTip(tr("detect_panel.overlay_tip"))
        self._overlay_btn.clicked.connect(self.export_overlay_requested.emit)
        for btn in (self._json_btn, self._csv_btn, self._overlay_btn):
            btn.setFixedHeight(28)
            btn.setCursor(Qt.PointingHandCursor)
            export_row.addWidget(btn)
        layout.addLayout(export_row)

        self._clear_btn = QPushButton(tr("detect_panel.clear_btn"), self)
        self._clear_btn.setFixedHeight(28)
        self._clear_btn.setCursor(Qt.PointingHandCursor)
        self._clear_btn.clicked.connect(self.clear_requested.emit)
        layout.addWidget(self._clear_btn)

    def _on_slider(self, value: int) -> None:
        threshold = value / 100.0
        self._score_label.setText(tr("detect_panel.score_filter", val=threshold))
        self.score_filter_changed.emit(threshold)

    def set_results(self, results: list) -> None:
        self._list.clear()
        for idx, item in enumerate(results, start=1):
            name = getattr(item, "class_name", "?")
            score = float(getattr(item, "score", 0.0))
            text = f"{idx:02d} · {name} · {score:.3f}"
            QListWidgetItem(text, self._list)
        self._result_count = len(results)
        self._count_label.setText(tr("detect_panel.visible_count", count=self._result_count))

    def set_score_filter(self, threshold: float) -> None:
        value = int(round(max(0.0, min(1.0, threshold)) * 100))
        self._score_slider.blockSignals(True)
        self._score_slider.setValue(value)
        self._score_label.setText(tr("detect_panel.score_filter", val=value / 100.0))
        self._score_slider.blockSignals(False)

    def retranslate_ui(self) -> None:
        self._title_label.setText(tr("detect_panel.title"))
        self._hint_label.setText(tr("detect_panel.hint"))
        self._score_label.setText(
            tr("detect_panel.score_filter", val=self._score_slider.value() / 100.0)
        )
        self._count_label.setText(tr("detect_panel.visible_count", count=self._result_count))
        self._run_btn.setText(tr("detect_panel.run_btn"))
        self._convert_btn.setText(tr("detect_panel.convert_btn"))
        self._json_btn.setText(tr("detect_panel.json_btn"))
        self._json_btn.setToolTip(tr("detect_panel.json_tip"))
        self._csv_btn.setText(tr("detect_panel.csv_btn"))
        self._csv_btn.setToolTip(tr("detect_panel.csv_tip"))
        self._overlay_btn.setText(tr("detect_panel.overlay_btn"))
        self._overlay_btn.setToolTip(tr("detect_panel.overlay_tip"))
        self._clear_btn.setText(tr("detect_panel.clear_btn"))
