"""Bottom-floating AI prompt & inference bar on the canvas."""
from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter
from PySide6.QtWidgets import (
    QAbstractButton,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QWidget,
)

from ..styles.theme_tokens import (
    ACCENT_CINNABAR,
    BG_CARD,
    BORDER_HAIRLINE,
    FONT_MONO,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
)


class ToggleSwitch(QAbstractButton):
    """Compact pill toggle switch (cinnabar active state)."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setFixedSize(36, 20)
        self.setCursor(Qt.PointingHandCursor)

    def sizeHint(self) -> QSize:
        return QSize(36, 20)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        track_rect = QRectF(1, 1, self.width() - 2, self.height() - 2)
        if not self.isEnabled():
            track_color = QColor("#E4DFD4")
        elif self.isChecked():
            track_color = QColor(ACCENT_CINNABAR)
        else:
            track_color = QColor("#D6CFC2")

        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(track_color))
        painter.drawRoundedRect(track_rect, 9.0, 9.0)

        knob_d = 14.0
        y = (self.height() - knob_d) / 2.0
        x = (self.width() - knob_d - 3.0) if self.isChecked() else 3.0
        painter.setBrush(QBrush(QColor("#FFFFFF")))
        painter.drawEllipse(QRectF(x, y, knob_d, knob_d))
        painter.end()


class FloatingAiBar(QFrame):
    """Floating bottom pill bar: prompt input, confidence slider, SAM3 toggle, Run button."""

    run_requested = Signal(str, float, bool)  # prompt, confidence, use_sam3
    confidence_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("floatingAiBar")
        self.setFixedHeight(48)
        self._has_image = False
        self._busy = False
        self._closed_set = False

        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(18)
        shadow.setOffset(0, 4)
        shadow.setColor(QColor(24, 24, 27, 28))
        self.setGraphicsEffect(shadow)

        self.setStyleSheet(
            f"""
            QFrame#floatingAiBar {{
                background-color: {BG_CARD};
                border: 1px solid {BORDER_HAIRLINE};
                border-radius: 10px;
            }}
            QLineEdit#aiPromptEdit {{
                background-color: #FFFFFF;
                border: 1px solid {BORDER_HAIRLINE};
                border-radius: 6px;
                padding: 5px 10px;
                color: {INK_PRIMARY};
                font-size: 12.5px;
            }}
            QLineEdit#aiPromptEdit:focus {{
                border-color: {ACCENT_CINNABAR};
            }}
            QLineEdit#aiPromptEdit:disabled {{
                background-color: #F2EFE8;
                color: {INK_MUTED};
            }}
            """
        )
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(10)

        self.prompt_input = QLineEdit(self)
        self.prompt_input.setObjectName("aiPromptEdit")
        self.prompt_input.setPlaceholderText("输入文本提示词: person, car")
        self.prompt_input.setMinimumWidth(220)
        self.prompt_input.setFixedHeight(32)
        self.prompt_input.returnPressed.connect(self._emit_run)
        layout.addWidget(self.prompt_input, stretch=1)

        self.conf_label = QLabel("置信度 0.25", self)
        self.conf_label.setStyleSheet(
            f"background: transparent; color: {INK_SECONDARY}; font-family: {FONT_MONO}; font-size: 12px;"
        )
        self.conf_label.setFixedWidth(84)
        layout.addWidget(self.conf_label)

        self.conf_slider = QSlider(Qt.Horizontal, self)
        self.conf_slider.setRange(5, 95)
        self.conf_slider.setValue(25)
        self.conf_slider.setFixedWidth(92)
        self.conf_slider.setCursor(Qt.PointingHandCursor)
        self.conf_slider.valueChanged.connect(self._on_slider_changed)
        layout.addWidget(self.conf_slider)

        sam_label = QLabel("SAM3", self)
        sam_label.setStyleSheet(
            f"background: transparent; color: {INK_SECONDARY}; font-size: 12px; font-weight: 500;"
        )
        layout.addWidget(sam_label)

        self.sam_switch = ToggleSwitch(self)
        self.sam_switch.setToolTip("检测后联动 SAM3 生成精细多边形")
        layout.addWidget(self.sam_switch)

        self.run_btn = QPushButton("运行检测", self)
        self.run_btn.setProperty("role", "primary")
        self.run_btn.setFixedHeight(32)
        self.run_btn.setMinimumWidth(84)
        self.run_btn.setCursor(Qt.PointingHandCursor)
        self.run_btn.clicked.connect(self._emit_run)
        layout.addWidget(self.run_btn)

        self._sync_enabled()

    def _on_slider_changed(self, value: int) -> None:
        conf = value / 100.0
        self.conf_label.setText(f"置信度 {conf:.2f}")
        self.confidence_changed.emit(conf)

    def _emit_run(self) -> None:
        if not self._has_image or self._busy:
            return
        self.run_requested.emit(
            self.get_prompt(),
            self.get_confidence(),
            self.is_sam3_enabled(),
        )

    def _sync_enabled(self) -> None:
        can_run = self._has_image and not self._busy
        self.run_btn.setEnabled(can_run)
        self.run_btn.setText("检测中..." if self._busy else "运行检测")
        self.prompt_input.setEnabled(self._has_image and not self._busy and not self._closed_set)
        self.conf_slider.setEnabled(self._has_image and not self._busy)
        self.sam_switch.setEnabled(self._has_image and not self._busy)

    # ==================== Public API ====================

    def set_has_image(self, has_image: bool) -> None:
        self._has_image = bool(has_image)
        self._sync_enabled()

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self._sync_enabled()

    def set_closed_set_mode(self, closed_set: bool) -> None:
        self._closed_set = bool(closed_set)
        if closed_set:
            self.prompt_input.setPlaceholderText("当前使用自定义 YOLO（无需文本提示）")
        else:
            self.prompt_input.setPlaceholderText("输入文本提示词: person, car")
        self._sync_enabled()

    def get_prompt(self) -> str:
        return self.prompt_input.text().strip()

    def set_prompt(self, text: str) -> None:
        self.prompt_input.setText(text)

    def get_confidence(self) -> float:
        return self.conf_slider.value() / 100.0

    def is_sam3_enabled(self) -> bool:
        return self.sam_switch.isChecked()
