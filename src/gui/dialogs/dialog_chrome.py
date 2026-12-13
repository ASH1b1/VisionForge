"""Shared warm-paper editorial dialog chrome helpers."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..styles.theme_tokens import (
    ACCENT_AMBER,
    ACCENT_CINNABAR,
    ACCENT_CINNABAR_TINT,
    ACCENT_JADE,
    ACCENT_JADE_TINT,
    BG_CARD,
    BG_PAPER,
    BG_PAPER_HOVER,
    BORDER_HAIRLINE,
    FONT_MONO,
    INK_PRIMARY,
    INK_SECONDARY,
)


def apply_dialog_chrome(dialog: QDialog, *, min_width: int = 440) -> None:
    """Apply consistent warm-paper surface styling and minimum width to a QDialog."""
    dialog.setMinimumWidth(min_width)
    dialog.setStyleSheet(
        f"""
        QDialog {{
            background-color: {BG_PAPER};
            color: {INK_PRIMARY};
        }}
        QFrame#dialogCard {{
            background-color: {BG_CARD};
            border: 1px solid {BORDER_HAIRLINE};
            border-radius: 8px;
        }}
        QFrame#dialogCard QLabel {{
            background: transparent;
        }}
        QFrame#dialogHairline {{
            background-color: {BORDER_HAIRLINE};
            min-height: 1px;
            max-height: 1px;
            border: none;
        }}
        """
    )


def make_dialog_header(title: str, subtitle: str = "", parent: QWidget | None = None) -> QWidget:
    """Create an editorial dialog masthead with title, optional subtitle, and bottom hairline."""
    wrap = QWidget(parent)
    wrap.setStyleSheet("background: transparent;")
    layout = QVBoxLayout(wrap)
    layout.setContentsMargins(0, 0, 0, 2)
    layout.setSpacing(3)

    title_lbl = QLabel(title, wrap)
    title_lbl.setStyleSheet(
        f"color: {INK_PRIMARY}; font-size: 17px; font-weight: 700; background: transparent;"
    )
    layout.addWidget(title_lbl)

    if subtitle:
        sub_lbl = QLabel(subtitle, wrap)
        sub_lbl.setWordWrap(True)
        sub_lbl.setStyleSheet(
            f"color: {INK_SECONDARY}; font-size: 12px; background: transparent;"
        )
        layout.addWidget(sub_lbl)

    layout.addSpacing(6)
    layout.addWidget(make_hairline(wrap))
    return wrap


def make_section_label(text: str, parent: QWidget | None = None) -> QLabel:
    """Create a crisp editorial section label (replaces heavy QGroupBox borders)."""
    lbl = QLabel(text, parent)
    lbl.setStyleSheet(
        f"color: {INK_SECONDARY}; font-size: 11.5px; font-weight: 600; "
        f"letter-spacing: 0.03em; background: transparent;"
    )
    return lbl


def make_card_frame(parent: QWidget | None = None) -> QFrame:
    """Create a #FAF8F4 card surface with 1px hairline border."""
    card = QFrame(parent)
    card.setObjectName("dialogCard")
    card.setStyleSheet(
        f"QFrame#dialogCard {{ background-color: {BG_CARD}; "
        f"border: 1px solid {BORDER_HAIRLINE}; border-radius: 8px; }}"
    )
    return card


def make_hairline(parent: QWidget | None = None) -> QFrame:
    """Create a 1px horizontal hairline divider."""
    line = QFrame(parent)
    line.setObjectName("dialogHairline")
    line.setFrameShape(QFrame.HLine)
    line.setStyleSheet(
        f"background-color: {BORDER_HAIRLINE}; min-height: 1px; max-height: 1px; border: none;"
    )
    return line


def set_button_role(btn: QPushButton, role: str) -> None:
    """Assign semantic role dynamic property and refresh QSS styling."""
    btn.setProperty("role", role)
    btn.setCursor(Qt.PointingHandCursor)
    btn.style().unpolish(btn)
    btn.style().polish(btn)


def make_pill_badge(
    text: str,
    bg: str = BG_PAPER_HOVER,
    fg: str = INK_SECONDARY,
    parent: QWidget | None = None,
) -> QLabel:
    """Create a compact rounded pill badge."""
    lbl = QLabel(text, parent)
    lbl.setAlignment(Qt.AlignCenter)
    lbl.setStyleSheet(
        f"background-color: {bg}; color: {fg}; border-radius: 5px; "
        f"padding: 2px 8px; font-size: 11px; font-weight: 600;"
    )
    return lbl


def make_keycap(text: str, parent: QWidget | None = None) -> QLabel:
    """Create a keyboard shortcut keycap pill."""
    lbl = QLabel(text, parent)
    lbl.setAlignment(Qt.AlignCenter)
    lbl.setStyleSheet(
        f"background-color: {BG_PAPER}; color: {INK_PRIMARY}; "
        f"border: 1px solid {BORDER_HAIRLINE}; border-radius: 4px; "
        f"padding: 2px 7px; font-family: {FONT_MONO}; font-size: 11px; font-weight: 600;"
    )
    return lbl


def make_notice_banner(
    text: str,
    tone: str = "amber",
    parent: QWidget | None = None,
) -> QLabel:
    """Create a warm-paper notice banner (amber | jade | cinnabar)."""
    tones = {
        "amber": ("#FBF3E4", ACCENT_AMBER, "#EAD8B8"),
        "jade": (ACCENT_JADE_TINT, ACCENT_JADE, "#BDD7C8"),
        "cinnabar": (ACCENT_CINNABAR_TINT, ACCENT_CINNABAR, "#EBC5BF"),
    }
    bg, fg, border = tones.get(tone, tones["amber"])
    lbl = QLabel(text, parent)
    lbl.setWordWrap(True)
    lbl.setStyleSheet(
        f"background-color: {bg}; color: {fg}; border: 1px solid {border}; "
        f"border-radius: 6px; padding: 7px 10px; font-size: 11.5px;"
    )
    return lbl
