"""Crisp QPainter-drawn monochrome vector icons for VisionForge UI."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap


def make_color_dot_icon(rgb: tuple[int, int, int], diameter: int = 10) -> QIcon:
    """Create a crisp circular dot icon at 2x resolution."""
    scale = 2
    canvas_sz = (diameter + 4) * scale
    pm = QPixmap(canvas_sz, canvas_sz)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(QColor(*rgb)))
    pad = 2 * scale
    d = diameter * scale
    p.drawEllipse(QRectF(pad, pad, d, d))
    p.end()
    pm.setDevicePixelRatio(scale)
    return QIcon(pm)


def make_icon(name: str, color: str = "#18181B", size: int = 18) -> QIcon:
    """Render a crisp 2x vector line icon by name."""
    scale = 2
    px = size * scale
    pm = QPixmap(px, px)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)

    pen = QPen(QColor(color), 1.6 * scale, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)

    s = float(px)
    u = s / 24.0  # 24x24 normalized grid

    if name == "save":
        p.drawRoundedRect(QRectF(4 * u, 4 * u, 16 * u, 16 * u), 2 * u, 2 * u)
        p.drawRect(QRectF(7 * u, 4 * u, 8 * u, 5 * u))
        p.drawRect(QRectF(7 * u, 13 * u, 10 * u, 7 * u))
    elif name == "undo":
        path = QPainterPath()
        path.moveTo(9 * u, 14 * u)
        path.lineTo(5 * u, 10 * u)
        path.lineTo(9 * u, 6 * u)
        p.drawPath(path)
        arc = QPainterPath()
        arc.moveTo(5.5 * u, 10 * u)
        arc.lineTo(14.5 * u, 10 * u)
        arc.quadTo(19 * u, 10 * u, 19 * u, 14.5 * u)
        arc.quadTo(19 * u, 18 * u, 15 * u, 18 * u)
        arc.lineTo(11 * u, 18 * u)
        p.drawPath(arc)
    elif name == "redo":
        path = QPainterPath()
        path.moveTo(15 * u, 14 * u)
        path.lineTo(19 * u, 10 * u)
        path.lineTo(15 * u, 6 * u)
        p.drawPath(path)
        arc = QPainterPath()
        arc.moveTo(18.5 * u, 10 * u)
        arc.lineTo(9.5 * u, 10 * u)
        arc.quadTo(5 * u, 10 * u, 5 * u, 14.5 * u)
        arc.quadTo(5 * u, 18 * u, 9 * u, 18 * u)
        arc.lineTo(13 * u, 18 * u)
        p.drawPath(arc)
    elif name == "export":
        p.drawRoundedRect(QRectF(4 * u, 6 * u, 14 * u, 14 * u), 2 * u, 2 * u)
        p.drawLine(QPointF(12 * u, 12 * u), QPointF(20 * u, 4 * u))
        p.drawLine(QPointF(15 * u, 4 * u), QPointF(20 * u, 4 * u))
        p.drawLine(QPointF(20 * u, 4 * u), QPointF(20 * u, 9 * u))
    elif name == "file":
        path = QPainterPath()
        path.moveTo(3.5 * u, 6.5 * u)
        path.lineTo(9.5 * u, 6.5 * u)
        path.lineTo(11.5 * u, 8.5 * u)
        path.lineTo(20.5 * u, 8.5 * u)
        path.lineTo(20.5 * u, 18.5 * u)
        path.lineTo(3.5 * u, 18.5 * u)
        path.closeSubpath()
        p.drawPath(path)
    elif name == "edit":
        path = QPainterPath()
        path.moveTo(15.5 * u, 4.5 * u)
        path.lineTo(19.5 * u, 8.5 * u)
        path.lineTo(9 * u, 19 * u)
        path.lineTo(4.5 * u, 19.5 * u)
        path.lineTo(5 * u, 15 * u)
        path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QPointF(13.5 * u, 6.5 * u), QPointF(17.5 * u, 10.5 * u))
    elif name == "view":
        p.drawRoundedRect(QRectF(3.5 * u, 4.5 * u, 17 * u, 15 * u), 2 * u, 2 * u)
        p.drawLine(QPointF(3.5 * u, 9 * u), QPointF(20.5 * u, 9 * u))
        p.drawLine(QPointF(9.5 * u, 9 * u), QPointF(9.5 * u, 19.5 * u))
    elif name == "model":
        p.drawRoundedRect(QRectF(6.5 * u, 6.5 * u, 11 * u, 11 * u), 1.8 * u, 1.8 * u)
        for pos in (9.5, 14.5):
            p.drawLine(QPointF(pos * u, 3.5 * u), QPointF(pos * u, 6.5 * u))
            p.drawLine(QPointF(pos * u, 17.5 * u), QPointF(pos * u, 20.5 * u))
            p.drawLine(QPointF(3.5 * u, pos * u), QPointF(6.5 * u, pos * u))
            p.drawLine(QPointF(17.5 * u, pos * u), QPointF(20.5 * u, pos * u))
        p.drawRect(QRectF(10 * u, 10 * u, 4 * u, 4 * u))
    elif name == "help":
        p.drawEllipse(QRectF(3.5 * u, 3.5 * u, 17 * u, 17 * u))
        q = QPainterPath()
        q.moveTo(9.5 * u, 9.2 * u)
        q.cubicTo(9.5 * u, 6.8 * u, 14.8 * u, 6.8 * u, 14.8 * u, 9.5 * u)
        q.cubicTo(14.8 * u, 11.4 * u, 12 * u, 11.6 * u, 12 * u, 13.8 * u)
        p.drawPath(q)
        p.setBrush(QBrush(QColor(color)))
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(12 * u, 16.8 * u), 1.1 * u, 1.1 * u)
    elif name == "tool_select":
        path = QPainterPath()
        path.moveTo(6 * u, 4 * u)
        path.lineTo(18 * u, 12 * u)
        path.lineTo(12.2 * u, 13.4 * u)
        path.lineTo(15.2 * u, 19 * u)
        path.lineTo(13 * u, 20 * u)
        path.lineTo(10 * u, 14.4 * u)
        path.lineTo(6 * u, 17.5 * u)
        path.closeSubpath()
        p.setBrush(QBrush(QColor(color)))
        p.drawPath(path)
    elif name == "tool_rect":
        p.drawRect(QRectF(5.5 * u, 5.5 * u, 13 * u, 13 * u))
        p.setBrush(QBrush(QColor("#FAF8F4")))
        for x in (5.5, 18.5):
            for y in (5.5, 18.5):
                p.drawRect(QRectF((x - 1.3) * u, (y - 1.3) * u, 2.6 * u, 2.6 * u))
    elif name == "tool_polygon":
        pts = [
            QPointF(6 * u, 9 * u),
            QPointF(13 * u, 4.5 * u),
            QPointF(19 * u, 10.5 * u),
            QPointF(16 * u, 18.5 * u),
            QPointF(7.5 * u, 17.5 * u),
        ]
        path = QPainterPath()
        path.moveTo(pts[0])
        for pt in pts[1:]:
            path.lineTo(pt)
        path.closeSubpath()
        p.drawPath(path)
        p.setBrush(QBrush(QColor("#FAF8F4")))
        for pt in pts:
            p.drawEllipse(pt, 1.5 * u, 1.5 * u)
    elif name == "tool_sam3":
        p.drawLine(QPointF(5 * u, 19 * u), QPointF(15 * u, 9 * u))
        # sparkle
        p.drawLine(QPointF(16 * u, 4 * u), QPointF(16 * u, 8 * u))
        p.drawLine(QPointF(14 * u, 6 * u), QPointF(18 * u, 6 * u))
        p.drawLine(QPointF(19.5 * u, 10 * u), QPointF(19.5 * u, 13 * u))
        p.drawLine(QPointF(18 * u, 11.5 * u), QPointF(21 * u, 11.5 * u))
    elif name == "tool_obb":
        path = QPainterPath()
        path.moveTo(13.5 * u, 4.5 * u)
        path.lineTo(19.5 * u, 10.5 * u)
        path.lineTo(10.5 * u, 19.5 * u)
        path.lineTo(4.5 * u, 13.5 * u)
        path.closeSubpath()
        p.drawPath(path)
    elif name == "tool_pose":
        p.drawEllipse(QPointF(12 * u, 5.8 * u), 2 * u, 2 * u)
        p.drawLine(QPointF(12 * u, 8 * u), QPointF(12 * u, 14.5 * u))
        p.drawLine(QPointF(6.5 * u, 10.5 * u), QPointF(17.5 * u, 10.5 * u))
        p.drawLine(QPointF(12 * u, 14.5 * u), QPointF(8 * u, 20 * u))
        p.drawLine(QPointF(12 * u, 14.5 * u), QPointF(16 * u, 20 * u))
    elif name == "first":
        p.drawLine(QPointF(6 * u, 6 * u), QPointF(6 * u, 18 * u))
        path = QPainterPath()
        path.moveTo(17 * u, 6.5 * u)
        path.lineTo(9.5 * u, 12 * u)
        path.lineTo(17 * u, 17.5 * u)
        path.closeSubpath()
        p.setBrush(QBrush(QColor(color)))
        p.drawPath(path)
    elif name == "prev":
        path = QPainterPath()
        path.moveTo(15.5 * u, 6.5 * u)
        path.lineTo(8.5 * u, 12 * u)
        path.lineTo(15.5 * u, 17.5 * u)
        p.drawPath(path)
    elif name == "play":
        path = QPainterPath()
        path.moveTo(8 * u, 5.5 * u)
        path.lineTo(18 * u, 12 * u)
        path.lineTo(8 * u, 18.5 * u)
        path.closeSubpath()
        p.setBrush(QBrush(QColor(color)))
        p.drawPath(path)
    elif name == "pause":
        p.setBrush(QBrush(QColor(color)))
        p.setPen(Qt.NoPen)
        p.drawRect(QRectF(7 * u, 6 * u, 3.5 * u, 12 * u))
        p.drawRect(QRectF(13.5 * u, 6 * u, 3.5 * u, 12 * u))
    elif name == "next":
        path = QPainterPath()
        path.moveTo(8.5 * u, 6.5 * u)
        path.lineTo(15.5 * u, 12 * u)
        path.lineTo(8.5 * u, 17.5 * u)
        p.drawPath(path)
    elif name == "last":
        p.drawLine(QPointF(18 * u, 6 * u), QPointF(18 * u, 18 * u))
        path = QPainterPath()
        path.moveTo(7 * u, 6.5 * u)
        path.lineTo(14.5 * u, 12 * u)
        path.lineTo(7 * u, 17.5 * u)
        path.closeSubpath()
        p.setBrush(QBrush(QColor(color)))
        p.drawPath(path)
    elif name == "minus":
        p.drawLine(QPointF(6 * u, 12 * u), QPointF(18 * u, 12 * u))
    elif name in ("plus", "add_plus"):
        p.drawLine(QPointF(6 * u, 12 * u), QPointF(18 * u, 12 * u))
        p.drawLine(QPointF(12 * u, 6 * u), QPointF(12 * u, 18 * u))
    elif name == "eye_open":
        eye = QPainterPath()
        eye.moveTo(3 * u, 12 * u)
        eye.quadTo(12 * u, 5 * u, 21 * u, 12 * u)
        eye.quadTo(12 * u, 19 * u, 3 * u, 12 * u)
        p.drawPath(eye)
        p.drawEllipse(QPointF(12 * u, 12 * u), 2.8 * u, 2.8 * u)
    elif name == "eye_off":
        eye = QPainterPath()
        eye.moveTo(3 * u, 12 * u)
        eye.quadTo(12 * u, 5.5 * u, 21 * u, 12 * u)
        eye.quadTo(12 * u, 18.5 * u, 3 * u, 12 * u)
        p.drawPath(eye)
        p.drawLine(QPointF(5 * u, 19 * u), QPointF(19 * u, 5 * u))
    elif name == "folder_empty":
        path = QPainterPath()
        path.moveTo(3 * u, 6 * u)
        path.lineTo(9.5 * u, 6 * u)
        path.lineTo(11.5 * u, 8.2 * u)
        path.lineTo(21 * u, 8.2 * u)
        path.lineTo(21 * u, 18.5 * u)
        path.lineTo(3 * u, 18.5 * u)
        path.closeSubpath()
        p.drawPath(path)

    p.end()
    pm.setDevicePixelRatio(scale)
    return QIcon(pm)
