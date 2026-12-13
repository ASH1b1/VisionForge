"""Categorized keyboard shortcuts reference dialog with keycap pills."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..styles.theme_tokens import INK_PRIMARY, INK_SECONDARY
from .dialog_chrome import (
    apply_dialog_chrome,
    make_card_frame,
    make_dialog_header,
    make_keycap,
    set_button_role,
)


class ShortcutsDialog(QDialog):
    """Editorial keyboard shortcuts dialog grouped by workflow."""

    GROUPS = (
        (
            "文件与工程",
            (
                ("Ctrl+O", "打开视频"),
                ("Ctrl+Shift+O", "打开图片目录"),
                ("Ctrl+Shift+P", "打开工程 (.gsproj)"),
                ("Ctrl+S", "保存工程"),
                ("Ctrl+E", "导出 YOLO 数据集"),
            ),
        ),
        (
            "帧导航与播放",
            (
                ("← / →", "上一帧 / 下一帧"),
                ("Shift+← / →", "快退 / 快进 10 帧"),
                ("Space", "播放 / 暂停"),
                ("Home / End", "首帧 / 末帧"),
            ),
        ),
        (
            "标注工具",
            (
                ("V / R / P", "选择 / 矩形 / 多边形"),
                ("A", "SAM 点选分割"),
                ("E", "删除标注工具"),
                ("Enter / Return", "确认 SAM 分割 / 闭合多边形"),
                ("Esc", "取消当前绘制 / 取消选中"),
            ),
        ),
        (
            "编辑与视图",
            (
                ("Ctrl+Z / Ctrl+Y", "撤销 / 重做"),
                ("Delete / Backspace", "删除选中 / 撤销点"),
                ("Ctrl+A / Ctrl+D", "全选 / 取消选中"),
                ("Ctrl+B / Ctrl+Shift+B", "切换左 / 右侧栏"),
                ("Ctrl+0 / ± / F11", "重置缩放 / 缩放 / 全屏"),
            ),
        ),
    )

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("键盘快捷键")
        apply_dialog_chrome(self, min_width=640)
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(14)

        layout.addWidget(
            make_dialog_header("键盘快捷键", "高效标注、SAM3 交互与帧导航常用按键一览", self)
        )

        grid = QGridLayout()
        grid.setSpacing(12)

        for idx, (group_title, rows) in enumerate(self.GROUPS):
            card = make_card_frame(self)
            c_layout = QVBoxLayout(card)
            c_layout.setContentsMargins(14, 12, 14, 12)
            c_layout.setSpacing(8)

            header = QLabel(group_title, card)
            header.setStyleSheet(
                f"color: {INK_PRIMARY}; font-size: 12.5px; font-weight: 700; background: transparent;"
            )
            c_layout.addWidget(header)

            for key_text, desc_text in rows:
                r = QHBoxLayout()
                r.setSpacing(8)
                desc = QLabel(desc_text, card)
                desc.setStyleSheet(f"color: {INK_SECONDARY}; font-size: 12px; background: transparent;")
                r.addWidget(desc, stretch=1)
                r.addWidget(make_keycap(key_text, card))
                c_layout.addLayout(r)

            c_layout.addStretch(1)
            grid.addWidget(card, idx // 2, idx % 2)

        layout.addLayout(grid)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        close_btn = QPushButton("关闭", self)
        set_button_role(close_btn, "primary")
        close_btn.setFixedWidth(88)
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)
