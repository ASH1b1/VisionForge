"""Model status management dialog with per-engine status cards and load/unload actions."""
from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..i18n import tr
from ..styles.theme_tokens import (
    ACCENT_CINNABAR,
    ACCENT_CINNABAR_TINT,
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
        self.setWindowTitle(tr("dialog.model_status.title"))
        self._model_ctrl = model_ctrl
        self._callbacks = {
            "grounding_dino": (on_load_grounding, on_unload_grounding),
            "sam3": (on_load_sam, on_unload_sam),
            "onnx_yolo": (on_load_yolo, on_unload_yolo),
        }
        self._cards: dict[str, dict] = {}
        self._progress_messages: dict[str, str] = {}
        apply_dialog_chrome(self, min_width=480)
        self._setup_ui()
        self._connect_model_ctrl_signals()
        self.refresh_status()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        layout.addWidget(
            make_dialog_header(
                tr("dialog.model_status.header"),
                tr("dialog.model_status.subtitle"),
                self,
            )
        )

        specs = (
            ("grounding_dino", tr("dialog.model_status.gdino_title"), tr("dialog.model_status.gdino_desc")),
            ("sam3", tr("dialog.model_status.sam3_title"), tr("dialog.model_status.sam3_desc")),
            ("onnx_yolo", tr("dialog.model_status.yolo_title"), tr("dialog.model_status.yolo_desc")),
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

            status_badge = make_pill_badge(tr("dialog.model_status.not_loaded"), BG_PAPER_HOVER, INK_SECONDARY, card)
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

            prog_lbl = QLabel("", card)
            prog_lbl.setWordWrap(True)
            prog_lbl.setStyleSheet(
                f"color: {ACCENT_CINNABAR}; font-size: 11px; font-weight: 600; background: transparent;"
            )
            prog_lbl.setVisible(False)
            info_col.addWidget(prog_lbl)

            prog_bar = QProgressBar(card)
            prog_bar.setRange(0, 0)
            prog_bar.setTextVisible(False)
            prog_bar.setFixedHeight(6)
            prog_bar.setVisible(False)
            info_col.addWidget(prog_bar)

            c_layout.addLayout(info_col, stretch=1)

            action_btn = QPushButton(tr("dialog.model_status.load"), card)
            action_btn.setFixedWidth(84)
            action_btn.clicked.connect(lambda _c=False, k=key: self._on_action_clicked(k))
            c_layout.addWidget(action_btn)

            self._cards[key] = {
                "badge": status_badge,
                "error": err_lbl,
                "progress_bar": prog_bar,
                "progress_label": prog_lbl,
                "button": action_btn,
            }
            layout.addWidget(card)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        close_btn = QPushButton(tr("common.close"), self)
        set_button_role(close_btn, "primary")
        close_btn.setFixedWidth(88)
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

    def _connect_model_ctrl_signals(self) -> None:
        ctrl = self._model_ctrl
        if ctrl is None:
            return
        sig_state = getattr(ctrl, "loading_state_changed", None)
        if sig_state is not None:
            sig_state.connect(self._on_loading_state_changed)
        sig_prog = getattr(ctrl, "loading_progress_changed", None)
        if sig_prog is not None:
            sig_prog.connect(self._on_loading_progress_changed)
        sig_status = getattr(ctrl, "model_status_changed", None)
        if sig_status is not None:
            sig_status.connect(self.refresh_status)

    def _disconnect_model_ctrl_signals(self) -> None:
        ctrl = self._model_ctrl
        if ctrl is None:
            return
        for sig_name, slot in (
            ("loading_state_changed", self._on_loading_state_changed),
            ("loading_progress_changed", self._on_loading_progress_changed),
            ("model_status_changed", self.refresh_status),
        ):
            sig = getattr(ctrl, sig_name, None)
            if sig is not None:
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass

    def _is_loading(self, key: str) -> bool:
        fn = getattr(self._model_ctrl, "is_model_loading", None)
        return bool(fn(key)) if callable(fn) else False

    def _on_loading_state_changed(self, model_key: str, is_loading: bool) -> None:
        if not is_loading:
            self._progress_messages.pop(model_key, None)
        self.refresh_status()

    def _on_loading_progress_changed(self, model_key: str, message: str) -> None:
        if model_key in self._cards:
            self._progress_messages[model_key] = message
            self.refresh_status()

    def refresh_status(self) -> None:
        status = self._model_ctrl.get_model_status() if self._model_ctrl is not None else {}
        sam_error = None
        if self._model_ctrl is not None and not status.get("sam3"):
            sam_model = self._model_ctrl.get_sam_model()
            if sam_model is not None and hasattr(sam_model, "get_last_error"):
                sam_error = sam_model.get_last_error()

        any_detector_loading = (
            self._is_loading("grounding_dino") or self._is_loading("onnx_yolo")
        )

        for key, widgets in self._cards.items():
            loading = self._is_loading(key)
            loaded = bool(status.get(key, False))
            badge: QLabel = widgets["badge"]
            btn: QPushButton = widgets["button"]
            err: QLabel = widgets["error"]
            prog_bar: QProgressBar = widgets["progress_bar"]
            prog_lbl: QLabel = widgets["progress_label"]
            load_cb, unload_cb = self._callbacks[key]

            if loading:
                badge.setText(tr("dialog.model_status.loading"))
                badge.setStyleSheet(
                    f"background-color: {ACCENT_CINNABAR_TINT}; color: {ACCENT_CINNABAR}; "
                    f"border: 1px solid #E5BEB7; border-radius: 5px; padding: 2px 8px; "
                    f"font-size: 11px; font-weight: 700;"
                )
                btn.setText(tr("dialog.model_status.loading_btn"))
                set_button_role(btn, "secondary")
                btn.setEnabled(False)
                msg = self._progress_messages.get(key) or tr("dialog.model_status.loading_hint")
                prog_lbl.setText(msg)
                prog_lbl.setVisible(True)
                prog_bar.setVisible(True)
                err.setVisible(False)
            elif loaded:
                badge.setText(tr("dialog.model_status.loaded"))
                badge.setStyleSheet(
                    f"background-color: {ACCENT_JADE_TINT}; color: {ACCENT_JADE}; "
                    f"border-radius: 5px; padding: 2px 8px; font-size: 11px; font-weight: 600;"
                )
                btn.setText(tr("dialog.model_status.unload"))
                set_button_role(btn, "secondary")
                if key in ("grounding_dino", "onnx_yolo"):
                    btn.setEnabled(unload_cb is not None and not any_detector_loading)
                else:
                    btn.setEnabled(unload_cb is not None)
                prog_lbl.setVisible(False)
                prog_bar.setVisible(False)
                err.setVisible(False)
            else:
                badge.setText(tr("dialog.model_status.not_loaded"))
                badge.setStyleSheet(
                    f"background-color: {BG_PAPER_HOVER}; color: {INK_SECONDARY}; "
                    f"border-radius: 5px; padding: 2px 8px; font-size: 11px; font-weight: 600;"
                )
                btn.setText(tr("dialog.model_status.load"))
                set_button_role(btn, "outline-cinnabar")
                if key in ("grounding_dino", "onnx_yolo"):
                    btn.setEnabled(load_cb is not None and not any_detector_loading)
                else:
                    btn.setEnabled(load_cb is not None)
                prog_lbl.setVisible(False)
                prog_bar.setVisible(False)
                if key == "sam3" and sam_error:
                    err.setText(tr("dialog.model_status.error_prefix", err=sam_error))
                    err.setVisible(True)
                else:
                    err.setVisible(False)

    def _on_action_clicked(self, key: str) -> None:
        if self._is_loading(key):
            return
        status = self._model_ctrl.get_model_status() if self._model_ctrl is not None else {}
        loaded = bool(status.get(key, False))
        load_cb, unload_cb = self._callbacks[key]
        cb = unload_cb if loaded else load_cb
        if cb is not None:
            cb()
            self.refresh_status()

    def done(self, result: int) -> None:
        self._disconnect_model_ctrl_signals()
        super().done(result)

    def closeEvent(self, event) -> None:
        self._disconnect_model_ctrl_signals()
        super().closeEvent(event)
