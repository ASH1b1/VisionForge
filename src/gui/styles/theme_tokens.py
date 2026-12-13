"""Warm archival-paper design tokens for VisionForge."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

# Surface & Paper Palette
BG_PAPER = "#F5F2EB"
BG_PAPER_HOVER = "#ECE7DC"
BG_PAPER_ACTIVE = "#E5DFD2"
BG_CANVAS = "#EAE5DA"
BG_CARD = "#FAF8F4"

# Ink & Typography Colors
INK_PRIMARY = "#18181B"
INK_SECONDARY = "#6B6860"
INK_MUTED = "#9A958A"

# Hairlines & Borders
BORDER_HAIRLINE = "#DDD7CB"
BORDER_STRONG = "#C9C1B2"

# Brand Accents
ACCENT_CINNABAR = "#C83E2B"
ACCENT_CINNABAR_HOVER = "#B13322"
ACCENT_CINNABAR_TINT = "#F5E2DE"

ACCENT_JADE = "#2D6A4F"
ACCENT_JADE_TINT = "#DDEBE3"

BADGE_TEST = "#9C968B"
BADGE_TEST_TINT = "#E6E1D7"

ACCENT_AMBER = "#B4690E"

# Font Families
FONT_SERIF = '"Georgia", "Noto Serif CJK SC", "Source Han Serif SC", "SimSun", serif'
FONT_UI = '"Segoe UI", "Microsoft YaHei UI", "PingFang SC", sans-serif'
FONT_MONO = '"Cascadia Code", "JetBrains Mono", "Consolas", monospace'

# Editorial Class Color Palette (Cinnabar & Forest Jade lead)
CLASS_PALETTE_RGB: tuple[Tuple[int, int, int], ...] = (
    (200, 62, 43),   # Cinnabar Red (#C83E2B) - e.g. car
    (45, 106, 79),   # Forest Jade (#2D6A4F)  - e.g. person
    (38, 92, 138),   # Blueprint Cobalt
    (180, 105, 14),  # Warm Ochre
    (118, 75, 138),  # Archival Plum
    (30, 122, 128),  # Verdigris Teal
    (158, 72, 48),   # Terracotta
    (82, 98, 52),    # Olive Moss
    (138, 62, 92),   # Muted Carmine
    (74, 85, 104),   # Slate Ink
)


def class_color_rgb(class_id: int | None) -> Tuple[int, int, int]:
    """Return consistent editorial RGB color for a class ID."""
    if class_id is None or class_id < 0:
        return CLASS_PALETTE_RGB[0]
    return CLASS_PALETTE_RGB[int(class_id) % len(CLASS_PALETTE_RGB)]


def class_color_hex(class_id: int | None) -> str:
    """Return hex color string for a class ID."""
    r, g, b = class_color_rgb(class_id)
    return f"#{r:02X}{g:02X}{b:02X}"


def load_archival_stylesheet(
    root: Path,
    stylesheet_relpath: str = "src/gui/styles/archival_paper.qss",
) -> str:
    """Load archival_paper.qss and resolve resource URLs against project root."""
    style_path = root / stylesheet_relpath
    if not style_path.exists():
        style_path = root / "src" / "gui" / "styles" / "archival_paper.qss"
    if not style_path.exists():
        return ""
    text = style_path.read_text(encoding="utf-8")
    check_url = (root / "src" / "gui" / "resources" / "check_white.png").resolve().as_posix()
    return text.replace("__CHECK_WHITE_URL__", check_url)
