"""Model status management dialog with per-engine status cards and load/unload actions."""
from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..styles.theme_tokens import (
    ACCENT_CINNABAR,
    ACCENT_JADE,
    ACCENT_JADE_TINT,
    BG_PAPER_HOVER,
    INK_PRIMARY,
    INK_SECONDARY,
)
from .dialog_chrome import (
    apply_dialog_chrome,
    make_card_frame,
    make_dialog_header,
    make_pill_badge,
    set_button_role,
)


class ModelStatusDialog(QDialog):
    """Editorial dialog displaying GroundingDINO, SAM3, and Custom YOLO ONNX status."""

    def __init__(
        self,
        model_ctrl,
        *,
        on_load_grounding: Optional[Callable[[], None]] = None,
        on_unload_grounding: Optional[Callable[[], None]] = None,
        on_load_sam: Optional[Callable[[], None]] = None,
        on_unload_sam: Optional[Callable[[], None]] = None,
        on_load_yolo: Optional[Callable[[], None]] = None,
        on_unload_yolo: Optional[Callable[[], None]] = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("模型状态")
        self._model_ctrl = model_ctrl
        self._callbacks = {
            "grounding_dino": (on_load_grounding, on_unload_grounding),
            "sam3": (on_load_sam, on_unload_sam),
            "onnx_yolo": (on_load_yolo, on_unload_yolo),
        }
        self._cards: dict[str, dict] = {}
        apply_dialog_chrome(self, min_width=480)
        self._setup_ui()
        self.refresh_status()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        layout.addWidget(
            make_dialog_header("模型引擎状态", "管理本地视觉检测与分割模型的内存驻留状态", self)
        )

        specs = (
            ("grounding_dino", "GroundingDINO", "开放词汇文本提示检测器（默认检测引擎）"),
            ("sam3", "SAM3 分割引擎", "交互式框转多边形与正负点精细分割模型"),
            ("onnx_yolo", "自定义 YOLO ONNX", "用户导出的封闭集 YOLOv8 / YOLO11 检测预标模型"),
        )
        for key, title, desc in specs:
            card = make_card_frame(self)
            c_layout = QHBoxLayout(card)
            c_layout.setContentsMargins(14, 11, 14, 11)
            c_layout.setSpacing(12)

            info_col = QVBoxLayout()
            info_col.setSpacing(3)
            title_row = QHBoxLayout()
            title_row.setSpacing(8)

            name_lbl = QLabel(title, card)
            name_lbl.setStyleSheet(
                f"color: {INK_PRIMARY}; font-size: 13px; font-weight: 700; background: transparent;"
            )
            title_row.addWidget(name_lbl)

            status_badge = make_pill_badge("○ 未加载", BG_PAPER_HOVER, INK_SECONDARY, card)
            title_row.addWidget(status_badge)
            title_row.addStretch(1)
            info_col.addLayout(title_row)

            desc_lbl = QLabel(desc, card)
            desc_lbl.setWordWrap(True)
            desc_lbl.setStyleSheet(f"color: {INK_SECONDARY}; font-size: 11.5px; background: transparent;")
            info_col.addWidget(desc_lbl)

            err_lbl = QLabel("", card)
            err_lbl.setWordWrap(True)
            err_lbl.setStyleSheet(f"color: {ACCENT_CINNABAR}; font-size: 11px; background: transparent;")
            err_lbl.setVisible(False)
            info_col.addWidget(err_lbl)

            c_layout.addLayout(info_col, stretch=1)

            action_btn = QPushButton("加载", card)
            action_btn.setFixedWidth(74)
            action_btn.clicked.connect(lambda _c=False, k=key: self._on_action_clicked(k))
            c_layout.addWidget(action_btn)

            self._cards[key] = {
                "badge": status_badge,
                "error": err_lbl,
                "button": action_btn,
            }
            layout.addWidget(card)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        close_btn = QPushButton("关闭", self)
        set_button_role(close_btn, "primary")
        close_btn.setFixedWidth(88)
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

    def refresh_status(self) -> None:
        status = self._model_ctrl.get_model_status() if self._model_ctrl is not None else {}
        sam_error = None
        if self._model_ctrl is not None and not status.get("sam3"):
            sam_model = self._model_ctrl.get_sam_model()
            if sam_model is not None and hasattr(sam_model, "get_last_error"):
                sam_error = sam_model.get_last_error()

        for key, widgets in self._cards.items():
            loaded = bool(status.get(key, False))
            badge: QLabel = widgets["badge"]
            btn: QPushButton = widgets["button"]
            err: QLabel = widgets["error"]

            if loaded:
                badge.setText("● 已加载")
                badge.setStyleSheet(
                    f"background-color: {ACCENT_JADE_TINT}; color: {ACCENT_JADE}; "
                    f"border-radius: 5px; padding: 2px 8px; font-size: 11px; font-weight: 600;"
                )
                btn.setText("卸载")
                set_button_role(btn, "secondary")
            else:
                badge.setText("○ 未加载")
                badge.setStyleSheet(
                    f"background-color: {BG_PAPER_HOVER}; color: {INK_SECONDARY}; "
                    f"border-radius: 5px; padding: 2px 8px; font-size: 11px; font-weight: 600;"
                )
                btn.setText("加载")
                set_button_role(btn, "outline-cinnabar")

            load_cb, unload_cb = self._callbacks[key]
            btn.setEnabled((unload_cb is not None) if loaded else (load_cb is not None))

            if key == "sam3" and sam_error and not loaded:
                err.setText(f"错误: {sam_error}")
                err.setVisible(True)
            else:
                err.setVisible(False)

    def _on_action_clicked(self, key: str) -> None:
        status = self._model_ctrl.get_model_status() if self._model_ctrl is not None else {}
        loaded = bool(status.get(key, False))
        load_cb, unload_cb = self._callbacks[key]
        cb = unload_cb if loaded else load_cb
        if cb is not None:
            cb()
            self.refresh_status()
