"""Batch replace class labels dialog."""
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
)

from ..styles.theme_tokens import INK_SECONDARY
from .dialog_chrome import (
    apply_dialog_chrome,
    make_card_frame,
    make_dialog_header,
    make_section_label,
    set_button_role,
)


class ReplaceClassDialog(QDialog):
    """Dialog to batch-replace annotation class labels."""

    ALL_CLASSES_KEY = -1

    def __init__(self, class_names: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("批量替换类别标签")
        self._class_names = class_names
        apply_dialog_chrome(self, min_width=420)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        layout.addWidget(
            make_dialog_header(
                "批量替换类别标签",
                f"当前工程共有 {len(self._class_names)} 个已注册类别",
                self,
            )
        )

        # Source & Target Card
        card = make_card_frame(self)
        c_layout = QVBoxLayout(card)
        c_layout.setContentsMargins(14, 12, 14, 12)
        c_layout.setSpacing(8)

        c_layout.addWidget(make_section_label("源类别（替换来源）", card))
        self._source_combo = QComboBox(card)
        self._source_combo.addItem("-- 所有类别 --", self.ALL_CLASSES_KEY)
        for class_id, name in sorted(self._class_names.items()):
            self._source_combo.addItem(f"{name}  (ID: {class_id})", class_id)
        c_layout.addWidget(self._source_combo)

        c_layout.addSpacing(4)
        c_layout.addWidget(make_section_label("目标类别（替换为）", card))
        self._target_input = QLineEdit(card)
        self._target_input.setPlaceholderText("输入目标类别名称...")
        c_layout.addWidget(self._target_input)

        layout.addWidget(card)

        # Scope Card
        scope_card = make_card_frame(self)
        s_layout = QVBoxLayout(scope_card)
        s_layout.setContentsMargins(14, 12, 14, 12)
        s_layout.setSpacing(6)
        s_layout.addWidget(make_section_label("替换范围", scope_card))

        self._scope_group = QButtonGroup(self)
        self._current_image_radio = QRadioButton("仅当前图片", scope_card)
        self._all_images_radio = QRadioButton("所有图片（全局替换，不可撤销）", scope_card)
        self._current_image_radio.setChecked(True)
        self._scope_group.addButton(self._current_image_radio, 0)
        self._scope_group.addButton(self._all_images_radio, 1)
        s_layout.addWidget(self._current_image_radio)
        s_layout.addWidget(self._all_images_radio)
        layout.addWidget(scope_card)

        hint = QLabel("若目标类别尚不存在，将自动注册到类别列表。", self)
        hint.setStyleSheet(f"color: {INK_SECONDARY}; font-size: 11px; background: transparent;")
        layout.addWidget(hint)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton("取消", self)
        set_button_role(cancel_btn, "secondary")
        cancel_btn.clicked.connect(self.reject)
        ok_btn = QPushButton("确认替换", self)
        set_button_role(ok_btn, "primary")
        ok_btn.clicked.connect(self.accept)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(ok_btn)
        layout.addLayout(btn_row)

    def get_source_class_id(self):
        return self._source_combo.currentData()

    def get_target_class_name(self):
        return self._target_input.text().strip()

    def is_current_image_only(self):
        return self._current_image_radio.isChecked()
