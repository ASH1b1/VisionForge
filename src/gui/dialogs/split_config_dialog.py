"""数据集划分配置对话框"""
import random
from typing import Dict

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from ..i18n import tr
from ..styles.theme_tokens import (
    ACCENT_CINNABAR,
    ACCENT_JADE,
    BADGE_TEST,
    FONT_MONO,
    INK_SECONDARY,
)
from ..utils.split_utils import allocate_split_counts
from .dialog_chrome import (
    apply_dialog_chrome,
    make_card_frame,
    make_dialog_header,
    make_section_label,
    set_button_role,
)


class SplitConfigDialog(QDialog):
    """导出数据集时弹出，让用户配置 train/val/test 划分比例"""

    def __init__(self, total_count: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("dialog.split.title"))
        apply_dialog_chrome(self, min_width=420)
        self._setup_ui(total_count)

    def _setup_ui(self, total_count: int):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        layout.addWidget(
            make_dialog_header(
                tr("dialog.split.title"),
                tr("dialog.split.subtitle", count=total_count),
                self,
            )
        )

        card = make_card_frame(self)
        c_layout = QVBoxLayout(card)
        c_layout.setContentsMargins(14, 12, 14, 12)
        c_layout.setSpacing(10)

        c_layout.addWidget(make_section_label(tr("dialog.split.presets_section"), card))
        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        for label, values in [
            ("8:1:1", (80, 10, 10)),
            ("8:2:0", (80, 20, 0)),
            ("7:2:1", (70, 20, 10)),
            (tr("dialog.split.all_train"), (100, 0, 0)),
        ]:
            btn = QPushButton(label, card)
            set_button_role(btn, "secondary")
            btn.setFixedHeight(26)
            btn.clicked.connect(lambda _=False, v=values: self._apply_preset(*v))
            preset_row.addWidget(btn)
        preset_row.addStretch(1)
        c_layout.addLayout(preset_row)

        c_layout.addWidget(make_section_label(tr("dialog.split.ratios_section"), card))
        ratio_row = QHBoxLayout()
        ratio_row.setSpacing(8)

        train_lbl = QLabel("Train", card)
        train_lbl.setStyleSheet(f"color: {ACCENT_JADE}; font-weight: 700; background: transparent;")
        ratio_row.addWidget(train_lbl)
        self._train_spin = self._make_spin(80, card)
        ratio_row.addWidget(self._train_spin)

        val_lbl = QLabel("Val", card)
        val_lbl.setStyleSheet(f"color: {ACCENT_CINNABAR}; font-weight: 700; background: transparent;")
        ratio_row.addWidget(val_lbl)
        self._val_spin = self._make_spin(10, card)
        ratio_row.addWidget(self._val_spin)

        test_lbl = QLabel("Test", card)
        test_lbl.setStyleSheet(f"color: {BADGE_TEST}; font-weight: 700; background: transparent;")
        ratio_row.addWidget(test_lbl)
        self._test_spin = self._make_spin(10, card)
        ratio_row.addWidget(self._test_spin)
        ratio_row.addStretch(1)
        c_layout.addLayout(ratio_row)

        self._sum_label = QLabel(tr("dialog.split.sum_ok"), card)
        self._sum_label.setStyleSheet(
            f"color: {ACCENT_JADE}; font-family: {FONT_MONO}; font-weight: 700; background: transparent;"
        )
        c_layout.addWidget(self._sum_label)
        layout.addWidget(card)

        self._fixed_seed = QCheckBox(tr("dialog.split.fixed_seed"), self)
        self._fixed_seed.setChecked(True)
        self._fixed_seed.setStyleSheet(f"color: {INK_SECONDARY}; background: transparent;")
        layout.addWidget(self._fixed_seed)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton(tr("common.cancel"), self)
        set_button_role(cancel_btn, "secondary")
        cancel_btn.clicked.connect(self.reject)
        self._ok_button = QPushButton(tr("dialog.split.apply"), self)
        set_button_role(self._ok_button, "primary")
        self._ok_button.clicked.connect(self.accept)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(self._ok_button)
        layout.addLayout(btn_row)

    def _make_spin(self, val: int, parent) -> QSpinBox:
        sp = QSpinBox(parent)
        sp.setRange(0, 100)
        sp.setValue(val)
        sp.setSuffix("%")
        sp.setFixedWidth(74)
        sp.valueChanged.connect(self._on_value_changed)
        return sp

    def _apply_preset(self, train: int, val: int, test: int):
        self._train_spin.blockSignals(True)
        self._val_spin.blockSignals(True)
        self._test_spin.blockSignals(True)
        self._train_spin.setValue(train)
        self._val_spin.setValue(val)
        self._test_spin.setValue(test)
        self._train_spin.blockSignals(False)
        self._val_spin.blockSignals(False)
        self._test_spin.blockSignals(False)
        self._on_value_changed()

    def _on_value_changed(self):
        total = (
            self._train_spin.value()
            + self._val_spin.value()
            + self._test_spin.value()
        )
        valid = total == 100
        if valid:
            self._sum_label.setText(tr("dialog.split.sum_ok"))
            self._sum_label.setStyleSheet(
                f"color: {ACCENT_JADE}; font-family: {FONT_MONO}; font-weight: 700; background: transparent;"
            )
        else:
            self._sum_label.setText(tr("dialog.split.sum_bad", total=total))
            self._sum_label.setStyleSheet(
                f"color: {ACCENT_CINNABAR}; font-family: {FONT_MONO}; font-weight: 700; background: transparent;"
            )
        self._ok_button.setEnabled(valid)

    def compute_split(self, n: int) -> Dict[int, str]:
        if n == 0:
            return {}

        train_pct = self._train_spin.value() / 100.0
        val_pct = self._val_spin.value() / 100.0
        test_pct = self._test_spin.value() / 100.0

        indices = list(range(n))
        seed = 42 if self._fixed_seed.isChecked() else None
        rng = random.Random(seed)
        rng.shuffle(indices)

        n_train, n_val, _n_test = allocate_split_counts(n, train_pct, val_pct, test_pct)
        train_end = n_train
        val_end = n_train + n_val

        result: Dict[int, str] = {}
        for pos, idx in enumerate(indices):
            if pos < train_end:
                result[idx] = "train"
            elif pos < val_end:
                result[idx] = "val"
            else:
                result[idx] = "test"
        return result
