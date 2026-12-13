"""Bespoke warm-paper About VisionForge dialog."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.product_config import get_product_config

from ..styles.theme_tokens import (
    BG_PAPER_HOVER,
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
        self.setWindowTitle(f"关于 {self._cfg.app_name}")
        apply_dialog_chrome(self, min_width=480)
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

        sub = QLabel("视觉工坊 · AI 辅助标注工作台（Annotate & Detect 一体）", self)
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

        cap_title = QLabel("核心工作流与格式支持", card)
        cap_title.setStyleSheet(
            f"color: {INK_PRIMARY}; font-size: 12.5px; font-weight: 600; background: transparent;"
        )
        card_layout.addWidget(cap_title)

        items = [
            ("Annotate 模式", "GroundingDINO 文本提示检测与 SAM3 框/点选交互式多边形分割"),
            ("Detect 预览模式", "非破坏性单帧与视频预览、置信度过滤与一键转入工程标注"),
            ("自定义 YOLO 预标", "支持加载 Ultralytics 导出的检测 ONNX 闭集预标"),
            ("全格式数据集生态", "YOLO（检测 / 分割 / 姿态 / OBB）、COCO、VOC 与 PNG Mask"),
        ]
        for name, desc in items:
            row = QHBoxLayout()
            row.setSpacing(8)
            k = QLabel(f"· {name}", card)
            k.setFixedWidth(124)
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

        # Footer meta + Close button
        footer_lbl = QLabel(
            "技术栈: PySide6 · OpenCV · PyTorch · Transformers\n"
            "许可协议: 自有代码 Apache License 2.0 ｜ sam3_src 遵循 Meta SAM License",
            self,
        )
        footer_lbl.setWordWrap(True)
        footer_lbl.setStyleSheet(f"color: {INK_SECONDARY}; font-size: 11px; background: transparent;")
        layout.addWidget(footer_lbl)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        close_btn = QPushButton("关闭", self)
        set_button_role(close_btn, "primary")
        close_btn.setFixedWidth(88)
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)
