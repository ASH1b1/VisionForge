"""Bespoke warm-paper About VisionForge dialog."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.product_config import get_product_config

from ..i18n import tr
from ..styles.theme_tokens import (
    ACCENT_CINNABAR,
    ACCENT_CINNABAR_TINT,
    BG_PAPER_HOVER,
    BORDER_HAIRLINE,
    FONT_MONO,
    FONT_SERIF,
    INK_PRIMARY,
    INK_SECONDARY,
)
from .dialog_chrome import (
    apply_dialog_chrome,
    make_card_frame,
    make_hairline,
    make_pill_badge,
    set_button_role,
)


class AboutDialog(QDialog):
    """Editorial About dialog displaying brand mark, version, capabilities, and licenses."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._cfg = get_product_config()
        self.setWindowTitle(tr("dialog.about.title", name=self._cfg.app_name))
        apply_dialog_chrome(self, min_width=540)
        self._setup_ui()

    def _load_logo(self) -> QPixmap | None:
        root = Path(__file__).resolve().parents[3]
        for rel in (
            getattr(self._cfg, "app_icon_relpath", "src/gui/resources/app_icon.png"),
            self._cfg.logo_filename,
        ):
            p = root / rel
            if p.exists():
                pm = QPixmap(str(p))
                if not pm.isNull():
                    return pm.scaled(64, 64, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        return None

    def _load_wechat_qr(self) -> QPixmap | None:
        root = Path(__file__).resolve().parents[3]
        for rel in (
            getattr(self._cfg, "wechat_qr_relpath", "assets/公众号.png"),
            "assets/公众号.png",
        ):
            p = root / rel
            if p.exists():
                pm = QPixmap(str(p))
                if not pm.isNull():
                    return pm.scaled(104, 104, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        return None

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 18)
        layout.setSpacing(14)

        # Brand masthead
        head = QHBoxLayout()
        head.setSpacing(14)

        logo_lbl = QLabel(self)
        logo_lbl.setFixedSize(64, 64)
        logo_lbl.setStyleSheet("background: transparent;")
        pm = self._load_logo()
        if pm is not None:
            logo_lbl.setPixmap(pm)
        head.addWidget(logo_lbl)

        title_col = QVBoxLayout()
        title_col.setSpacing(4)
        title_row = QHBoxLayout()
        title_row.setSpacing(8)
        brand = QLabel(self._cfg.app_name, self)
        brand.setStyleSheet(
            f"font-family: {FONT_SERIF}; font-size: 24px; font-weight: 700; "
            f"color: {INK_PRIMARY}; background: transparent;"
        )
        title_row.addWidget(brand)
        ver_pill = make_pill_badge(f"v{self._cfg.app_version}", BG_PAPER_HOVER, INK_SECONDARY, self)
        ver_pill.setStyleSheet(
            ver_pill.styleSheet() + f" font-family: {FONT_MONO};"
        )
        title_row.addWidget(ver_pill)
        title_row.addStretch(1)
        title_col.addLayout(title_row)

        sub = QLabel(tr("dialog.about.subtitle"), self)
        sub.setStyleSheet(f"color: {INK_SECONDARY}; font-size: 12px; background: transparent;")
        title_col.addWidget(sub)
        head.addLayout(title_col, stretch=1)
        layout.addLayout(head)

        layout.addWidget(make_hairline(self))

        # Capabilities card
        card = make_card_frame(self)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(14, 12, 14, 12)
        card_layout.setSpacing(8)

        cap_title = QLabel(tr("dialog.about.cap_title"), card)
        cap_title.setStyleSheet(
            f"color: {INK_PRIMARY}; font-size: 12.5px; font-weight: 600; background: transparent;"
        )
        card_layout.addWidget(cap_title)

        items = [
            (tr("dialog.about.cap_1_k"), tr("dialog.about.cap_1_v")),
            (tr("dialog.about.cap_2_k"), tr("dialog.about.cap_2_v")),
            (tr("dialog.about.cap_3_k"), tr("dialog.about.cap_3_v")),
            (tr("dialog.about.cap_4_k"), tr("dialog.about.cap_4_v")),
        ]
        for name, desc in items:
            row = QHBoxLayout()
            row.setSpacing(8)
            k = QLabel(f"· {name}", card)
            k.setFixedWidth(138)
            k.setStyleSheet(
                f"color: {INK_PRIMARY}; font-size: 12px; font-weight: 600; background: transparent;"
            )
            v = QLabel(desc, card)
            v.setWordWrap(True)
            v.setStyleSheet(f"color: {INK_SECONDARY}; font-size: 12px; background: transparent;")
            row.addWidget(k, alignment=Qt.AlignTop)
            row.addWidget(v, stretch=1)
            card_layout.addLayout(row)

        layout.addWidget(card)

        # WeChat Official Account QR & Support card
        community_card = QFrame(self)
        community_card.setObjectName("aboutCommunityCard")
        community_card.setStyleSheet(
            "QFrame#aboutCommunityCard { background-color: #EDE8DD; "
            "border: 1px solid #DFD8CA; border-radius: 8px; } "
            "QFrame#aboutCommunityCard QLabel { background: transparent; }"
        )
        comm_layout = QHBoxLayout(community_card)
        comm_layout.setContentsMargins(14, 12, 14, 12)
        comm_layout.setSpacing(16)

        comm_left = QVBoxLayout()
        comm_left.setSpacing(6)

        comm_head = QHBoxLayout()
        comm_head.setSpacing(8)
        accent_bar = QFrame(community_card)
        accent_bar.setFixedSize(3, 13)
        accent_bar.setStyleSheet(
            f"background-color: {ACCENT_CINNABAR}; border-radius: 1px; border: none;"
        )
        comm_head.addWidget(accent_bar)

        comm_title = QLabel(tr("dialog.about.comm_title"), community_card)
        comm_title.setStyleSheet(
            f"color: {INK_PRIMARY}; font-size: 12.5px; font-weight: 700; background: transparent;"
        )
        comm_head.addWidget(comm_title)

        gzh_pill = make_pill_badge(
            tr("dialog.about.gzh_pill"), ACCENT_CINNABAR_TINT, ACCENT_CINNABAR, community_card
        )
        gzh_pill.setStyleSheet(gzh_pill.styleSheet() + " border: 1px solid #EBC5BF;")
        comm_head.addWidget(gzh_pill)
        comm_head.addStretch(1)
        comm_left.addLayout(comm_head)

        contact_lbl = QLabel(
            tr("dialog.about.contact"),
            community_card,
        )
        contact_lbl.setWordWrap(True)
        contact_lbl.setStyleSheet(
            f"color: {INK_PRIMARY}; font-size: 12px; background: transparent;"
        )
        comm_left.addWidget(contact_lbl)

        tip_lbl = QLabel(
            tr("dialog.about.tip"),
            community_card,
        )
        tip_lbl.setWordWrap(True)
        tip_lbl.setStyleSheet(
            f"color: {INK_SECONDARY}; font-size: 11.5px; background: transparent;"
        )
        comm_left.addWidget(tip_lbl)
        comm_left.addStretch(1)
        comm_layout.addLayout(comm_left, stretch=1)

        comm_right = QVBoxLayout()
        comm_right.setSpacing(4)
        comm_right.setAlignment(Qt.AlignCenter)

        qr_box = QFrame(community_card)
        qr_box.setFixedSize(116, 116)
        qr_box.setStyleSheet(
            f"background-color: #FFFFFF; border: 1px solid {BORDER_HAIRLINE}; border-radius: 8px;"
        )
        qr_box_layout = QVBoxLayout(qr_box)
        qr_box_layout.setContentsMargins(6, 6, 6, 6)
        qr_box_layout.setAlignment(Qt.AlignCenter)

        self.qr_label = QLabel(qr_box)
        self.qr_label.setAlignment(Qt.AlignCenter)
        self.qr_label.setStyleSheet("background: transparent; border: none;")
        qr_pm = self._load_wechat_qr()
        if qr_pm is not None:
            self.qr_label.setPixmap(qr_pm)
        else:
            self.qr_label.setText(tr("dialog.about.qr_missing"))
            self.qr_label.setStyleSheet(
                f"color: {INK_SECONDARY}; font-size: 11px; background: transparent; border: none;"
            )
        qr_box_layout.addWidget(self.qr_label)
        comm_right.addWidget(qr_box, alignment=Qt.AlignCenter)

        qr_caption = QLabel(tr("dialog.about.qr_caption"), community_card)
        qr_caption.setAlignment(Qt.AlignCenter)
        qr_caption.setStyleSheet(
            f"color: {INK_SECONDARY}; font-size: 10.5px; background: transparent;"
        )
        comm_right.addWidget(qr_caption)
        comm_layout.addLayout(comm_right)

        layout.addWidget(community_card)

        # Footer copyright, license & tech stack + Close button
        self.copyright_label = QLabel(
            tr("dialog.about.copyright_html", ink=INK_PRIMARY),
            self,
        )
        self.copyright_label.setWordWrap(True)
        self.copyright_label.setStyleSheet(
            f"color: {INK_SECONDARY}; font-size: 11px; line-height: 1.45; background: transparent;"
        )
        layout.addWidget(self.copyright_label)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        close_btn = QPushButton(tr("common.close"), self)
        set_button_role(close_btn, "primary")
        close_btn.setFixedWidth(88)
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)
