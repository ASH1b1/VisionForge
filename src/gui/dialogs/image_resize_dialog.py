"""Image resize dialog — standalone preprocessing tool (PySide6)."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from PIL import Image, ImageOps

from ..i18n import tr
from ..styles.theme_tokens import FONT_MONO, INK_SECONDARY
from ..utils.image_preprocess_common import collect_images, existing_targets
from ..utils.image_resize import plan_resize_outputs, process_resize_one
from .dialog_chrome import (
    apply_dialog_chrome,
    make_card_frame,
    make_dialog_header,
    make_section_label,
    set_button_role,
)


class ResizeWorker(QThread):
    progress = Signal(int, str)  # 0-100, message
    finished_ok = Signal(int, int, bool)  # success, skipped, cancelled

    def __init__(
        self,
        images: list[Path],
        input_path: Path,
        target: tuple[int, int],
        mode: str,
        output_dir: Path | None,
        suffix: str,
        pad_color: tuple[int, int, int],
        quality: int,
        parent=None,
    ):
        super().__init__(parent)
        self._images = images
        self._input_path = input_path
        self._target = target
        self._mode = mode
        self._output_dir = output_dir
        self._suffix = suffix
        self._pad_color = pad_color
        self._quality = quality
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        success = 0
        skipped = 0
        total = len(self._images)
        for i, src in enumerate(self._images):
            if self._cancel:
                self.finished_ok.emit(success, skipped, True)
                return
            try:
                process_resize_one(
                    src,
                    self._input_path,
                    self._target,
                    self._mode,
                    self._output_dir,
                    self._suffix,
                    self._pad_color,
                    self._quality,
                )
                success += 1
                msg = f"[OK] {src.name} ({i + 1}/{total})"
            except Exception as e:
                skipped += 1
                msg = f"[FAIL] {src.name}: {e}"
            pct = int((i + 1) / total * 100) if total else 100
            self.progress.emit(pct, msg)

        self.finished_ok.emit(success, skipped, False)


def _spin(min_v: int, max_v: int, value: int, width: int = 80) -> QSpinBox:
    sp = QSpinBox()
    sp.setRange(min_v, max_v)
    sp.setValue(value)
    sp.setFixedWidth(width)
    sp.setAlignment(Qt.AlignRight)
    return sp


class ImageResizeDialog(QDialog):
    """Batch/single image resize tool."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("dialog.resize.title"))
        apply_dialog_chrome(self, min_width=540)
        self.resize(580, 680)
        self._worker: ResizeWorker | None = None
        self._busy = False
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)

        layout.addWidget(
            make_dialog_header(
                tr("dialog.resize.header"),
                tr("dialog.resize.subtitle"),
                self,
            )
        )

        # ---- Source Card ----
        src_card = make_card_frame(self)
        src_col = QVBoxLayout(src_card)
        src_col.setContentsMargins(12, 10, 12, 10)
        src_col.setSpacing(8)
        src_col.addWidget(make_section_label(tr("dialog.resize.src_section"), src_card))

        src_row = QHBoxLayout()
        self._src_edit = QLineEdit(src_card)
        self._src_edit.setPlaceholderText(tr("dialog.resize.src_placeholder"))
        btn_file = QPushButton(tr("dialog.resize.pick_file"), src_card)
        btn_file.setMinimumWidth(86)
        btn_file.clicked.connect(self._browse_file)
        btn_dir = QPushButton(tr("dialog.resize.pick_dir"), src_card)
        btn_dir.setMinimumWidth(94)
        btn_dir.clicked.connect(self._browse_dir)
        src_row.addWidget(self._src_edit, 1)
        src_row.addWidget(btn_file)
        src_row.addWidget(btn_dir)
        src_col.addLayout(src_row)

        self._recursive_cb = QCheckBox(tr("dialog.resize.recursive"), src_card)
        self._recursive_cb.setChecked(False)
        src_col.addWidget(self._recursive_cb)
        layout.addWidget(src_card)

        # ---- Size & Mode Card ----
        param_card = make_card_frame(self)
        param_col = QVBoxLayout(param_card)
        param_col.setContentsMargins(12, 10, 12, 10)
        param_col.setSpacing(8)
        param_col.addWidget(make_section_label(tr("dialog.resize.params_section"), param_card))

        size_row = QHBoxLayout()
        size_row.setSpacing(8)
        self._width_spin = _spin(1, 65535, 800)
        self._height_spin = _spin(1, 65535, 600)
        detect_btn = QPushButton(tr("dialog.resize.detect_res"), param_card)
        detect_btn.clicked.connect(self._detect_resolution)
        size_row.addWidget(QLabel(tr("dialog.resize.width")))
        size_row.addWidget(self._width_spin)
        size_row.addWidget(QLabel("×"))
        size_row.addWidget(QLabel(tr("dialog.resize.height")))
        size_row.addWidget(self._height_spin)
        size_row.addStretch(1)
        size_row.addWidget(detect_btn)
        param_col.addLayout(size_row)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(14)
        self._mode_group = QButtonGroup(self)
        self._mode_fit = QRadioButton(tr("dialog.resize.mode_fit"), param_card)
        self._mode_fill = QRadioButton(tr("dialog.resize.mode_fill"), param_card)
        self._mode_exact = QRadioButton(tr("dialog.resize.mode_exact"), param_card)
        self._mode_fit.setChecked(True)
        for i, rb in enumerate((self._mode_fit, self._mode_fill, self._mode_exact)):
            self._mode_group.addButton(rb, i)
            mode_row.addWidget(rb)
        mode_row.addStretch(1)
        param_col.addLayout(mode_row)

        opts_row = QHBoxLayout()
        opts_row.setSpacing(8)
        opts_row.addWidget(QLabel(tr("dialog.resize.pad_rgb")))
        self._r_spin = _spin(0, 255, 0, 58)
        self._g_spin = _spin(0, 255, 0, 58)
        self._b_spin = _spin(0, 255, 0, 58)
        for spin in (self._r_spin, self._g_spin, self._b_spin):
            opts_row.addWidget(spin)
        opts_row.addSpacing(10)
        opts_row.addWidget(QLabel(tr("dialog.resize.quality")))
        self._quality_spin = _spin(1, 100, 90, 64)
        opts_row.addWidget(self._quality_spin)
        opts_row.addStretch(1)
        param_col.addLayout(opts_row)
        layout.addWidget(param_card)

        # ---- Output Card ----
        out_card = make_card_frame(self)
        out_col = QVBoxLayout(out_card)
        out_col.setContentsMargins(12, 10, 12, 10)
        out_col.setSpacing(8)
        out_col.addWidget(make_section_label(tr("dialog.resize.out_section"), out_card))

        out_row = QHBoxLayout()
        out_row.addWidget(QLabel(tr("dialog.resize.out_dir")))
        self._out_edit = QLineEdit(out_card)
        self._out_edit.setPlaceholderText(tr("dialog.resize.out_placeholder"))
        out_btn = QPushButton(tr("common.browse"), out_card)
        out_btn.setFixedWidth(72)
        out_btn.clicked.connect(self._browse_output)
        out_row.addWidget(self._out_edit, 1)
        out_row.addWidget(out_btn)
        out_col.addLayout(out_row)

        suffix_row = QHBoxLayout()
        suffix_row.addWidget(QLabel(tr("dialog.resize.suffix")))
        self._suffix_edit = QLineEdit("_resized", out_card)
        self._suffix_edit.setFixedWidth(140)
        suffix_row.addWidget(self._suffix_edit)
        suffix_row.addStretch(1)
        out_col.addLayout(suffix_row)
        layout.addWidget(out_card)

        # ---- Progress + log ----
        self._progress = QProgressBar(self)
        self._progress.setValue(0)
        self._progress.setFixedHeight(10)
        layout.addWidget(self._progress)

        self._status = QLabel(tr("common.ready"), self)
        self._status.setStyleSheet(f"color: {INK_SECONDARY}; font-size: 11.5px; background: transparent;")
        layout.addWidget(self._status)

        self._log = QTextEdit(self)
        self._log.setReadOnly(True)
        self._log.setMinimumHeight(80)
        self._log.setMaximumHeight(140)
        self._log.setPlaceholderText(tr("dialog.resize.log_placeholder"))
        self._log.setStyleSheet(f"font-family: {FONT_MONO}; font-size: 11px;")
        layout.addWidget(self._log)

        # ---- Buttons ----
        btn_row = QHBoxLayout()
        self._run_btn = QPushButton(tr("dialog.resize.run_btn"), self)
        set_button_role(self._run_btn, "primary")
        self._run_btn.setMinimumWidth(100)
        self._run_btn.clicked.connect(self._start)
        self._cancel_btn = QPushButton(tr("common.cancel"), self)
        set_button_role(self._cancel_btn, "secondary")
        self._cancel_btn.setMinimumWidth(80)
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.clicked.connect(self._on_cancel_clicked)
        self._close_btn = QPushButton(tr("common.close"), self)
        set_button_role(self._close_btn, "secondary")
        self._close_btn.setMinimumWidth(80)
        self._close_btn.clicked.connect(self.reject)
        btn_row.addWidget(self._run_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self._cancel_btn)
        btn_row.addWidget(self._close_btn)
        layout.addLayout(btn_row)

        self._interactive_widgets: list[QWidget] = [
            self._src_edit,
            btn_file,
            btn_dir,
            self._recursive_cb,
            self._width_spin,
            self._height_spin,
            detect_btn,
            self._mode_fit,
            self._mode_fill,
            self._mode_exact,
            self._r_spin,
            self._g_spin,
            self._b_spin,
            self._quality_spin,
            self._out_edit,
            out_btn,
            self._suffix_edit,
            self._run_btn,
            self._close_btn,
        ]

    def _append_log(self, msg: str):
        self._log.append(msg)

    def _browse_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("dialog.resize.pick_file_title"),
            "",
            tr("common.images_filter"),
        )
        if path:
            self._src_edit.setText(path)

    def _browse_dir(self):
        path = QFileDialog.getExistingDirectory(self, tr("dialog.resize.pick_dir_title"))
        if path:
            self._src_edit.setText(path)

    def _browse_output(self):
        path = QFileDialog.getExistingDirectory(self, tr("dialog.resize.pick_out_title"))
        if path:
            self._out_edit.setText(path)

    def _detect_resolution(self):
        src = self._src_edit.text().strip()
        if not src:
            QMessageBox.warning(self, tr("common.tip"), tr("dialog.resize.warn_no_src"))
            return
        p = Path(src)
        if not p.is_file():
            QMessageBox.warning(self, tr("common.tip"), tr("dialog.resize.warn_single_only"))
            return
        try:
            with Image.open(p) as img:
                img = ImageOps.exif_transpose(img) or img
                w, h = img.size
            self._width_spin.setValue(w)
            self._height_spin.setValue(h)
            self._append_log(tr("dialog.resize.log_res", name=p.name, w=w, h=h))
        except Exception as e:
            QMessageBox.critical(self, tr("common.error"), tr("dialog.resize.read_err", err=e))

    def _current_mode(self) -> str:
        idx = self._mode_group.checkedId()
        return ("fit", "fill", "exact")[idx]

    def _set_busy(self, busy: bool):
        self._busy = busy
        for w in self._interactive_widgets:
            w.setEnabled(not busy)
        self._cancel_btn.setEnabled(busy)

    def _start(self):
        if self._busy:
            return

        src = self._src_edit.text().strip()
        if not src:
            QMessageBox.warning(self, tr("common.tip"), tr("dialog.resize.warn_no_src_or_dir"))
            return
        src_path = Path(src)
        if not src_path.exists():
            QMessageBox.critical(
                self, tr("common.error"), tr("dialog.resize.path_not_found", path=src)
            )
            return

        tw = self._width_spin.value()
        th = self._height_spin.value()
        images = collect_images(src_path, recursive=self._recursive_cb.isChecked())
        if not images:
            QMessageBox.warning(self, tr("common.tip"), tr("dialog.resize.no_supported"))
            return

        out_str = self._out_edit.text().strip()
        output_dir = Path(out_str) if out_str else None
        suffix = self._suffix_edit.text().strip() or "_resized"

        planned = plan_resize_outputs(images, src_path, output_dir, suffix)
        conflicts = existing_targets(planned)
        if conflicts:
            reply = QMessageBox.question(
                self,
                tr("common.confirm_overwrite"),
                tr("dialog.resize.overwrite_msg", count=len(conflicts)),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

        mode = self._current_mode()
        pad = (self._r_spin.value(), self._g_spin.value(), self._b_spin.value())
        quality = self._quality_spin.value()

        self._set_busy(True)
        self._progress.setValue(0)
        self._status.setText(
            tr("dialog.resize.start_msg", count=len(images), w=tw, h=th, mode=mode)
        )
        self._append_log(self._status.text())

        self._worker = ResizeWorker(
            images,
            src_path,
            (tw, th),
            mode,
            output_dir,
            suffix,
            pad,
            quality,
            parent=self,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.start()

    def _on_progress(self, pct: int, msg: str):
        self._progress.setValue(pct)
        self._status.setText(msg)
        self._append_log(msg)

    def _on_finished(self, success: int, skipped: int, cancelled: bool):
        self._set_busy(False)
        if cancelled:
            summary = tr("dialog.resize.done_cancelled", ok=success, skip=skipped)
        else:
            summary = tr("dialog.resize.done_ok", ok=success) + (
                tr("dialog.resize.done_skip_suffix", skip=skipped) if skipped else ""
            )
            self._progress.setValue(100)
        self._status.setText(summary)
        self._append_log(summary)
        self._worker = None

    def _on_cancel_clicked(self):
        if self._worker and self._busy:
            self._worker.cancel()
            self._status.setText(tr("common.cancelling"))
            self._cancel_btn.setEnabled(False)

    def reject(self):
        if self._busy:
            return
        super().reject()

    def closeEvent(self, event):
        if self._busy:
            event.ignore()
            return
        super().closeEvent(event)
