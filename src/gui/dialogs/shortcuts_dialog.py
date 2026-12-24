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

from ..i18n import tr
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

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(tr("dialog.shortcuts.title"))
        apply_dialog_chrome(self, min_width=640)
        self._setup_ui()

    def _build_groups(self):
        return (
            (
                tr("dialog.shortcuts.g_file"),
                (
                    ("Ctrl+O", tr("dialog.shortcuts.open_video")),
                    ("Ctrl+Shift+O", tr("dialog.shortcuts.open_images")),
                    ("Ctrl+Shift+P", tr("dialog.shortcuts.open_project")),
                    ("Ctrl+S", tr("dialog.shortcuts.save_project")),
                    ("Ctrl+E", tr("dialog.shortcuts.export_yolo")),
                ),
            ),
            (
                tr("dialog.shortcuts.g_nav"),
                (
                    ("← / →", tr("dialog.shortcuts.prev_next")),
                    ("Shift+← / →", tr("dialog.shortcuts.skip_10")),
                    ("Space", tr("dialog.shortcuts.play_pause")),
                    ("Home / End", tr("dialog.shortcuts.first_last")),
                ),
            ),
            (
                tr("dialog.shortcuts.g_tools"),
                (
                    ("V / R / P", tr("dialog.shortcuts.v_r_p")),
                    ("A", tr("dialog.shortcuts.sam_click")),
                    ("E", tr("dialog.shortcuts.eraser")),
                    ("Enter / Return", tr("dialog.shortcuts.enter")),
                    ("Esc", tr("dialog.shortcuts.esc")),
                ),
            ),
            (
                tr("dialog.shortcuts.g_edit"),
                (
                    ("Ctrl+Z / Ctrl+Y", tr("dialog.shortcuts.undo_redo")),
                    ("Delete / Backspace", tr("dialog.shortcuts.del_bs")),
                    ("Ctrl+A / Ctrl+D", tr("dialog.shortcuts.sel_desel")),
                    ("Ctrl+B / Ctrl+Shift+B", tr("dialog.shortcuts.toggle_panels")),
                    ("Ctrl+0 / ± / F11", tr("dialog.shortcuts.zoom_fs")),
                ),
            ),
        )

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(14)

        layout.addWidget(
            make_dialog_header(
                tr("dialog.shortcuts.title"),
                tr("dialog.shortcuts.subtitle"),
                self,
            )
        )

        grid = QGridLayout()
        grid.setSpacing(12)

        for idx, (group_title, rows) in enumerate(self._build_groups()):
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
        close_btn = QPushButton(tr("common.close"), self)
        set_button_role(close_btn, "primary")
        close_btn.setFixedWidth(88)
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)
