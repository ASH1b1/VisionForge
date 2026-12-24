"""36px bottom playback & zoom bar under the central canvas."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QToolButton,
    QWidget,
)

from ..i18n import tr
from ..styles.theme_tokens import (
    BG_PAPER,
    BG_PAPER_HOVER,
    BORDER_HAIRLINE,
    FONT_MONO,
    INK_PRIMARY,
    INK_SECONDARY,
)
from ..utils.ui_icons import make_icon


class PlaybackBar(QFrame):
    """36px bottom frame navigation, slider, status toast, and zoom bar."""

    first_requested = Signal()
    prev_requested = Signal()
    play_toggled = Signal()
    next_requested = Signal()
    last_requested = Signal()
    slider_changed = Signal(int)
    zoom_out_requested = Signal()
    zoom_in_requested = Signal()
    zoom_reset_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("playbackBar")
        self.setFixedHeight(36)
        self.setStyleSheet(
            f"""
            QFrame#playbackBar {{
                background-color: {BG_PAPER};
                border-top: 1px solid {BORDER_HAIRLINE};
            }}
            QToolButton#pbBtn {{
                background: transparent;
                border: none;
                border-radius: 5px;
                padding: 2px;
            }}
            QToolButton#pbBtn:hover {{
                background-color: {BG_PAPER_HOVER};
            }}
            QPushButton#zoomPctBtn {{
                background: transparent;
                border: none;
                border-radius: 4px;
                padding: 2px 6px;
                color: {INK_SECONDARY};
                font-family: {FONT_MONO};
                font-size: 12px;
            }}
            QPushButton#zoomPctBtn:hover {{
                background-color: {BG_PAPER_HOVER};
                color: {INK_PRIMARY};
            }}
            """
        )

        self._status_timer = QTimer(self)
        self._status_timer.setSingleShot(True)
        self._status_timer.timeout.connect(self._clear_status)

        self._build_ui()

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 0, 14, 0)
        layout.setSpacing(6)

        self.frame_label = QLabel("0 / 0", self)
        self.frame_label.setStyleSheet(
            f"background: transparent; color: {INK_SECONDARY}; font-family: {FONT_MONO}; font-size: 12px;"
        )
        self.frame_label.setMinimumWidth(56)
        layout.addWidget(self.frame_label)

        self.first_btn = self._make_btn("first", tr("playback.first_tip"), self.first_requested.emit)
        self.prev_btn = self._make_btn("prev", tr("playback.prev_tip"), self.prev_requested.emit)
        self.play_btn = self._make_btn("play", tr("playback.play_tip"), self.play_toggled.emit)
        self.play_btn.setCheckable(True)
        self.next_btn = self._make_btn("next", tr("playback.next_tip"), self.next_requested.emit)
        self.last_btn = self._make_btn("last", tr("playback.last_tip"), self.last_requested.emit)

        for btn in (self.first_btn, self.prev_btn, self.play_btn, self.next_btn, self.last_btn):
            layout.addWidget(btn)

        layout.addSpacing(4)

        self.frame_slider = QSlider(Qt.Horizontal, self)
        self.frame_slider.setMinimum(0)
        self.frame_slider.setMaximum(0)
        self.frame_slider.setCursor(Qt.PointingHandCursor)
        self.frame_slider.valueChanged.connect(self.slider_changed.emit)
        layout.addWidget(self.frame_slider, stretch=1)

        self.status_label = QLabel("", self)
        self.status_label.setStyleSheet(
            f"background: transparent; color: {INK_SECONDARY}; font-size: 11.5px; padding: 0 6px;"
        )
        self.status_label.setMaximumWidth(280)
        layout.addWidget(self.status_label)

        self.zoom_btn = QPushButton("100%", self)
        self.zoom_btn.setObjectName("zoomPctBtn")
        self.zoom_btn.setToolTip(tr("playback.zoom_reset_tip"))
        self.zoom_btn.setCursor(Qt.PointingHandCursor)
        self.zoom_btn.clicked.connect(self.zoom_reset_requested.emit)
        layout.addWidget(self.zoom_btn)

        self.zoom_out_btn = self._make_btn("minus", tr("playback.zoom_out_tip"), self.zoom_out_requested.emit, size=14)
        self.zoom_in_btn = self._make_btn("plus", tr("playback.zoom_in_tip"), self.zoom_in_requested.emit, size=14)
        layout.addWidget(self.zoom_out_btn)
        layout.addWidget(self.zoom_in_btn)

    def _make_btn(self, icon_name: str, tooltip: str, slot, size: int = 15) -> QToolButton:
        btn = QToolButton(self)
        btn.setObjectName("pbBtn")
        btn.setIcon(make_icon(icon_name, INK_SECONDARY, size))
        btn.setIconSize(QSize(size, size))
        btn.setFixedSize(26, 26)
        btn.setToolTip(tooltip)
        btn.setCursor(Qt.PointingHandCursor)
        btn.clicked.connect(slot)
        return btn

    # ==================== Public API ====================

    def set_frame_info(self, current_idx: int, total: int) -> None:
        if total <= 0:
            self.frame_label.setText("0 / 0")
            self.frame_slider.blockSignals(True)
            self.frame_slider.setMaximum(0)
            self.frame_slider.setValue(0)
            self.frame_slider.blockSignals(False)
            return
        self.frame_label.setText(f"{current_idx + 1} / {total}")
        self.frame_slider.blockSignals(True)
        self.frame_slider.setMaximum(total - 1)
        self.frame_slider.setValue(current_idx)
        self.frame_slider.blockSignals(False)

    def set_playing(self, playing: bool) -> None:
        self.play_btn.setChecked(playing)
        self.play_btn.setIcon(make_icon("pause" if playing else "play", INK_PRIMARY if playing else INK_SECONDARY, 15))

    def set_zoom(self, zoom: float) -> None:
        self.zoom_btn.setText(f"{int(round(zoom * 100))}%")

    def retranslate_ui(self) -> None:
        self.first_btn.setToolTip(tr("playback.first_tip"))
        self.prev_btn.setToolTip(tr("playback.prev_tip"))
        self.play_btn.setToolTip(tr("playback.play_tip"))
        self.next_btn.setToolTip(tr("playback.next_tip"))
        self.last_btn.setToolTip(tr("playback.last_tip"))
        self.zoom_btn.setToolTip(tr("playback.zoom_reset_tip"))
        self.zoom_out_btn.setToolTip(tr("playback.zoom_out_tip"))
        self.zoom_in_btn.setToolTip(tr("playback.zoom_in_tip"))

    def show_status(self, message: str, timeout_ms: int = 3000) -> None:
        self._status_timer.stop()
        elided = self.status_label.fontMetrics().elidedText(
            message or "", Qt.ElideRight, self.status_label.maximumWidth()
        )
        self.status_label.setText(elided)
        self.status_label.setToolTip(message or "")
        if message and timeout_ms > 0:
            self._status_timer.start(timeout_ms)

    def _clear_status(self) -> None:
        self.status_label.setText("")
        self.status_label.setToolTip("")
