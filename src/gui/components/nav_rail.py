"""56px left vertical navigation rail for File/Edit/View/Model/Help menus."""
from __future__ import annotations

from PySide6.QtCore import QPoint, QSize, Qt
from PySide6.QtWidgets import QFrame, QMenu, QToolButton, QVBoxLayout, QWidget

from ..i18n import tr
from ..styles.theme_tokens import (
    ACCENT_CINNABAR,
    BG_PAPER,
    BG_PAPER_HOVER,
    BORDER_HAIRLINE,
    INK_PRIMARY,
    INK_SECONDARY,
)
from ..utils.ui_icons import make_icon


class NavRail(QFrame):
    """56px left vertical rail with 5 categorized menu triggers."""

    ITEMS = (
        ("file", "nav.file", "file"),
        ("edit", "nav.edit", "edit"),
        ("view", "nav.view", "view"),
        ("model", "nav.model", "model"),
        ("help", "nav.help", "help"),
    )

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("navRail")
        self.setFixedWidth(56)
        self.setStyleSheet(
            f"""
            QFrame#navRail {{
                background-color: {BG_PAPER};
                border-right: 1px solid {BORDER_HAIRLINE};
            }}
            QToolButton#railBtn {{
                background: transparent;
                border: none;
                border-left: 3px solid transparent;
                border-radius: 0px;
                padding: 6px 2px;
                color: {INK_SECONDARY};
                font-size: 11px;
                font-weight: 500;
            }}
            QToolButton#railBtn:hover {{
                background-color: {BG_PAPER_HOVER};
                color: {INK_PRIMARY};
            }}
            QToolButton#railBtn[active="true"] {{
                background-color: #EFEAE0;
                border-left: 3px solid {ACCENT_CINNABAR};
                color: {ACCENT_CINNABAR};
                font-weight: 600;
            }}
            """
        )
        self._buttons: dict[str, QToolButton] = {}
        self._menus: dict[str, QMenu] = {}
        self._active_key = "file"
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 6, 0, 8)
        layout.setSpacing(2)

        for key, label_key, icon_name in self.ITEMS:
            btn = QToolButton(self)
            btn.setObjectName("railBtn")
            btn.setText(tr(label_key))
            btn.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            btn.setIconSize(QSize(18, 18))
            btn.setFixedSize(55, 52)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setProperty("iconName", icon_name)
            btn.clicked.connect(lambda _checked=False, k=key: self._on_clicked(k))
            layout.addWidget(btn)
            self._buttons[key] = btn

        layout.addStretch(1)
        self.set_active("file")

    def retranslate_ui(self) -> None:
        for key, label_key, _icon_name in self.ITEMS:
            btn = self._buttons.get(key)
            if btn is not None:
                btn.setText(tr(label_key))

    def set_menu(self, key: str, menu: QMenu) -> None:
        self._menus[key] = menu

    def set_active(self, key: str) -> None:
        self._active_key = key
        for k, btn in self._buttons.items():
            is_active = k == key
            btn.setProperty("active", "true" if is_active else "false")
            icon_name = btn.property("iconName") or k
            color = ACCENT_CINNABAR if is_active else INK_SECONDARY
            btn.setIcon(make_icon(icon_name, color, 18))
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _on_clicked(self, key: str) -> None:
        self.set_active(key)
        menu = self._menus.get(key)
        btn = self._buttons.get(key)
        if menu is not None and btn is not None:
            pos = btn.mapToGlobal(QPoint(btn.width(), 0))
            menu.exec(pos)
