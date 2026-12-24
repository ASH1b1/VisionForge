"""Status-bar busy indicator and prominent banner for model weight loading."""
from __future__ import annotations

from collections import OrderedDict
import time
from typing import Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QProgressBar, QWidget

from ..i18n import tr
from ..styles.theme_tokens import (
    ACCENT_CINNABAR,
    ACCENT_CINNABAR_TINT,
    FONT_MONO,
    INK_PRIMARY,
)

_MODEL_DISPLAY_KEYS = {
    "grounding_dino": "GroundingDINO",
    "sam3": "SAM3",
    "onnx_yolo": "YOLO ONNX",
}


def make_model_load_progress_bar() -> QProgressBar:
    bar = QProgressBar()
    bar.setObjectName("modelLoadProgress")
    bar.setRange(0, 0)
    bar.setTextVisible(False)
    bar.setMaximumWidth(180)
    bar.setFixedHeight(14)
    bar.setVisible(False)
    return bar


class ModelLoadBanner(QFrame):
    """Prominent full-width banner shown beneath TopBar while model weights load."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("modelLoadBanner")
        self.setFixedHeight(38)
        self.setStyleSheet(
            f"""
            QFrame#modelLoadBanner {{
                background-color: {ACCENT_CINNABAR_TINT};
                border-left: 4px solid {ACCENT_CINNABAR};
                border-bottom: 1px solid #E5BEB7;
            }}
            """
        )

        self._active_models: OrderedDict[str, str] = OrderedDict()
        self._started_at: Optional[float] = None

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._update_elapsed)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 0, 14, 0)
        layout.setSpacing(10)

        self.badge_label = QLabel(tr("model_banner.badge"), self)
        self.badge_label.setAlignment(Qt.AlignCenter)
        self.badge_label.setStyleSheet(
            f"background-color: {ACCENT_CINNABAR}; color: #FFFFFF; "
            f"border-radius: 5px; padding: 2px 9px; font-size: 11px; font-weight: 700;"
        )
        layout.addWidget(self.badge_label)

        self.message_label = QLabel("", self)
        self.message_label.setStyleSheet(
            f"background: transparent; color: {INK_PRIMARY}; "
            f"font-size: 12.5px; font-weight: 700;"
        )
        layout.addWidget(self.message_label, stretch=1)

        self.elapsed_label = QLabel("00:00", self)
        self.elapsed_label.setStyleSheet(
            f"background: transparent; color: {ACCENT_CINNABAR}; "
            f"font-family: {FONT_MONO}; font-size: 11.5px; font-weight: 700;"
        )
        layout.addWidget(self.elapsed_label)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedWidth(180)
        self.progress_bar.setFixedHeight(10)
        layout.addWidget(self.progress_bar)

        self.setVisible(False)

    @staticmethod
    def _display_name(model_key: str) -> str:
        return _MODEL_DISPLAY_KEYS.get(model_key, model_key)

    def start_loading(self, model_key: str, detail: str = "") -> None:
        if not self._active_models:
            self._started_at = time.monotonic()
            self.elapsed_label.setText("00:00")
            self._timer.start()
        self._active_models[model_key] = detail or self._active_models.get(model_key, "")
        self._active_models.move_to_end(model_key)
        self._refresh_text()
        self.setVisible(True)

    def update_message(self, model_key: str, detail: str) -> None:
        if model_key not in self._active_models:
            return
        self._active_models[model_key] = detail or ""
        self._active_models.move_to_end(model_key)
        self._refresh_text()

    def finish_loading(self, model_key: str) -> None:
        self._active_models.pop(model_key, None)
        if not self._active_models:
            self._timer.stop()
            self._started_at = None
            self.setVisible(False)
        else:
            self._refresh_text()

    def is_active(self) -> bool:
        return bool(self._active_models)

    def _refresh_text(self) -> None:
        if not self._active_models:
            self.message_label.setText("")
            return
        model_key, detail = next(reversed(self._active_models.items()))
        name = self._display_name(model_key)
        if detail:
            text = tr("model_banner.loading_model_detail", model=name, detail=detail)
        else:
            text = tr("model_banner.loading_model", model=name, hint=tr("model_banner.wait_hint"))
        self.message_label.setText(text)
        self.message_label.setToolTip(text)

    def _update_elapsed(self) -> None:
        if self._started_at is None:
            return
        secs = max(0, int(time.monotonic() - self._started_at))
        self.elapsed_label.setText(f"{secs // 60:02d}:{secs % 60:02d}")

    def retranslate_ui(self) -> None:
        self.badge_label.setText(tr("model_banner.badge"))
        if self._active_models:
            self._refresh_text()
