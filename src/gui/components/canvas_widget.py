"""Central drafting canvas: coordinate rulers, empty state, drag-drop, overlays, and FloatingAiBar."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QMessageBox, QPushButton, QWidget

from ..i18n import is_chinese, tr
from ..models.app_state import Tool
from ..styles.theme_tokens import (
    ACCENT_CINNABAR,
    ACCENT_JADE,
    BG_CANVAS,
    BORDER_HAIRLINE,
    BORDER_STRONG,
    CLASS_PALETTE_RGB,
    FONT_MONO,
    INK_PRIMARY,
    INK_SECONDARY,
)
from ..utils.annotation_draw import (
    keypoint_draw_items,
    keypoint_radius_px,
    obb_corners,
    resolved_kind,
    should_draw_aabb,
)
from ..utils.class_utils import coerce_class_id
from ..utils.drop_paths import classify_dropped_paths
from ..utils.hit_testing import HIT_RADIUS_PX, edge_hit_insert, vertex_hit_index
from ..utils.polygon_edit import yolo_bbox_from_polygon
from .floating_ai_bar import FloatingAiBar

RULER_TOP_H = 22
RULER_LEFT_W = 34
AI_BAR_BOTTOM_MARGIN = 14
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


class CanvasWidget(QWidget):
    """中间测绘画布 - 刻度尺、空状态取景器、标注绘制与悬浮 AI 栏"""

    # Signals
    frame_requested = Signal(int)
    zoom_changed = Signal(float)
    annotation_selected = Signal(int)
    annotation_modified = Signal(int, tuple)
    annotation_created = Signal(int, tuple)
    annotation_deleted = Signal(int)
    polygon_created = Signal(int, tuple, list)
    polygon_edited = Signal(int, list, tuple)
    sam_click_at = Signal(float, float, int)  # x_norm, y_norm, label 1=fg 0=bg
    sam_confirm_requested = Signal()
    import_requested = Signal()
    paths_dropped = Signal(str, list)  # kind, list[Path]
    class_required_for_tool = Signal(str)  # "rectangle" | "polygon"

    CLASS_COLORS = list(CLASS_PALETTE_RGB)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._image: Optional[QImage] = None
        self._annotations = []
        self._class_names = {}

        # View transform
        self._zoom = 1.0
        self._offset = QPointF(RULER_LEFT_W, RULER_TOP_H)
        self._image_rect = QRectF()

        # Interaction state
        self._tool = Tool.SELECT
        self._selected_class_id = None
        self._hovered_annotation_id = None
        self._selected_ids: set = set()
        self._dragging = False
        self._creating = False
        self._create_start_pos = QPointF()
        self._create_current_pos = QPointF()
        self._panning = False
        self._last_pan_pos = QPointF()

        # Polygon state
        self._polygon_vertices: List[Tuple[float, float]] = []
        self._polygon_preview_pos: Optional[QPointF] = None

        # Vertex drag / SAM click state
        self._dragging_vertex: Optional[Tuple[int, int]] = None
        self._vertex_drag_polygon: Optional[List[Tuple[float, float]]] = None
        self._vertex_drag_origin: Optional[List[Tuple[float, float]]] = None
        self._highlighted_vertex: Optional[Tuple[int, int]] = None
        self._sam_points: List[Tuple[float, float, int]] = []
        self._sam_preview_polygon: Optional[List[Tuple[float, float]]] = None
        self._sam_bound_id: Optional[int] = None

        # Callbacks
        self._get_annotations_callback = None
        self._get_class_names_callback = None

        # Detect-mode overlay
        self._detection_overlays = []
        self._show_annotations = True
        self._show_detections = False
        self._detection_score_filter = 0.0

        # Empty-state brand icon
        self._empty_logo = self._load_brand_logo()

        # Widget setup
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAcceptDrops(True)
        self.setMinimumSize(420, 320)

        # Empty-state import CTA button
        self.import_btn = QPushButton(tr("canvas.import_btn"), self)
        self.import_btn.setProperty("role", "outline-cinnabar")
        self.import_btn.setMinimumWidth(116)
        self.import_btn.setFixedHeight(32)
        self.import_btn.setCursor(Qt.PointingHandCursor)
        self.import_btn.clicked.connect(self.import_requested.emit)

        # Bottom-floating AI toolbar
        self.floating_ai_bar = FloatingAiBar(self)
        self.floating_ai_bar.set_has_image(False)

        self._layout_overlays()

    @staticmethod
    def _load_brand_logo() -> Optional[QPixmap]:
        root = Path(__file__).resolve().parents[3]
        for rel in ("src/gui/resources/app_icon.png", "logo.png"):
            p = root / rel
            if p.exists():
                pm = QPixmap(str(p))
                if not pm.isNull():
                    return pm
        return None

    # ==================== Public API ====================

    def set_callbacks(self, get_annotations, get_class_names):
        self._get_annotations_callback = get_annotations
        self._get_class_names_callback = get_class_names

    def set_detection_overlays(self, results: list | None, score_filter: float = 0.0):
        self._detection_overlays = list(results or [])
        self._detection_score_filter = float(score_filter)
        self.update()

    def set_overlay_visibility(self, *, show_annotations: bool = True, show_detections: bool = False):
        self._show_annotations = show_annotations
        self._show_detections = show_detections
        self.update()

    def _refresh_annotations(self):
        if self._get_annotations_callback:
            self._annotations = self._get_annotations_callback()
        if self._get_class_names_callback:
            self._class_names = self._get_class_names_callback()
        self.update()

    def set_selected_ids(self, ids: set) -> None:
        self._selected_ids = ids
        if self._highlighted_vertex and self._highlighted_vertex[0] not in ids:
            self._highlighted_vertex = None
        self.update()

    def set_image(self, image: QImage | None):
        self._image = image
        has_img = image is not None and not image.isNull()
        self.import_btn.setVisible(not has_img)
        self.floating_ai_bar.set_has_image(has_img)
        if has_img:
            self._fit_image_to_view()
        self._layout_overlays()
        self.update()

    def set_tool(self, tool: Tool):
        self._tool = tool
        self._reset_interaction_state()
        if tool == Tool.SAM_CLICK:
            self.setContextMenuPolicy(Qt.PreventContextMenu)
        else:
            self.setContextMenuPolicy(Qt.DefaultContextMenu)
        self.update()

    def set_sam_session_overlay(
        self,
        points: list | None = None,
        polygon: list | None = None,
        bound_id: int | None = None,
    ) -> None:
        self._sam_points = list(points or [])
        self._sam_preview_polygon = list(polygon) if polygon else None
        self._sam_bound_id = bound_id
        self.update()

    def set_selected_class_id(self, class_id: int):
        self._selected_class_id = class_id

    def set_zoom(self, zoom: float):
        self._zoom = max(0.1, min(zoom, 10.0))
        self._fit_image_to_view()
        self.update()
        self.zoom_changed.emit(self._zoom)

    def fit_to_viewport(self) -> None:
        """Fit image cleanly within the drafting viewport."""
        if self._image is None or self._image.isNull():
            self.set_zoom(1.0)
            return
        avail_w = max(100, self.width() - RULER_LEFT_W - 24)
        avail_h = max(100, self.height() - RULER_TOP_H - 80)
        scale_x = avail_w / max(1, self._image.width())
        scale_y = avail_h / max(1, self._image.height())
        self.set_zoom(min(scale_x, scale_y, 1.0))

    def retranslate_ui(self) -> None:
        self.import_btn.setText(tr("canvas.import_btn"))
        self.import_btn.adjustSize()
        self.import_btn.setMinimumWidth(116)
        self.import_btn.setFixedHeight(32)
        self.floating_ai_bar.retranslate_ui()
        self._layout_overlays()
        self.update()

    # ==================== Geometry & Layout ====================

    def _layout_overlays(self) -> None:
        inner_x = RULER_LEFT_W
        inner_y = RULER_TOP_H
        inner_w = max(200, self.width() - RULER_LEFT_W)
        inner_h = max(200, self.height() - RULER_TOP_H)

        # Floating AI bar centered near bottom
        bar_w = min(680, max(380, inner_w - 48))
        bar_h = self.floating_ai_bar.height()
        bar_x = inner_x + (inner_w - bar_w) // 2
        bar_y = self.height() - bar_h - AI_BAR_BOTTOM_MARGIN
        self.floating_ai_bar.setGeometry(bar_x, bar_y, bar_w, bar_h)
        self.floating_ai_bar.raise_()

        # Empty-state import button centered below subtitle
        if not self.import_btn.isHidden():
            center_x = inner_x + inner_w // 2
            center_y = inner_y + (inner_h - 60) // 2
            btn_x = center_x - self.import_btn.width() // 2
            btn_y = center_y + 68
            self.import_btn.move(btn_x, btn_y)
            self.import_btn.raise_()

    def _fit_image_to_view(self):
        if self._image is None:
            return
        img_width = self._image.width() * self._zoom
        img_height = self._image.height() * self._zoom

        avail_w = max(1, self.width() - RULER_LEFT_W)
        avail_h = max(1, self.height() - RULER_TOP_H)

        self._offset.setX(RULER_LEFT_W + max(0.0, (avail_w - img_width) / 2.0))
        self._offset.setY(RULER_TOP_H + max(0.0, (avail_h - img_height) / 2.0))

        self._image_rect = QRectF(
            self._offset.x(),
            self._offset.y(),
            img_width,
            img_height,
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_image_to_view()
        self._layout_overlays()

    # ==================== Drag & Drop ====================

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
            kind, _ = classify_dropped_paths(paths, IMAGE_EXTENSIONS)
            if kind != "none":
                event.acceptProposedAction()
                return
        event.ignore()

    def dropEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
            kind, items = classify_dropped_paths(paths, IMAGE_EXTENSIONS)
            if kind != "none" and items:
                event.acceptProposedAction()
                self.paths_dropped.emit(kind, items)
                return
        event.ignore()

    # ==================== Painting ====================

    def paintEvent(self, event):
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.fillRect(self.rect(), QColor(BG_CANVAS))

            if self._image is None or self._image.isNull():
                self._draw_empty_state(painter)
                self._draw_rulers(painter, has_image=False)
                return

            # Clip image & overlays to inner drafting area
            painter.save()
            painter.setClipRect(
                QRectF(
                    RULER_LEFT_W,
                    RULER_TOP_H,
                    max(0, self.width() - RULER_LEFT_W),
                    max(0, self.height() - RULER_TOP_H),
                )
            )

            self._draw_image(painter)

            if self._show_annotations:
                self._refresh_annotations()
                self._draw_annotations(painter)

            if self._show_detections:
                self._draw_detection_overlays(painter)

            if self._creating and self._show_annotations:
                self._draw_creating_bbox(painter)

            if self._show_annotations and self._tool == Tool.POLYGON and self._polygon_vertices:
                self._draw_polygon_preview(painter)

            if self._show_annotations and self._tool == Tool.SAM_CLICK:
                self._draw_sam_click_overlay(painter)

            painter.restore()
            self._draw_rulers(painter, has_image=True)
        finally:
            painter.end()

    def _draw_empty_state(self, painter: QPainter) -> None:
        painter.save()
        inner_x = RULER_LEFT_W
        inner_y = RULER_TOP_H
        inner_w = max(200, self.width() - RULER_LEFT_W)
        inner_h = max(200, self.height() - RULER_TOP_H)

        cx = inner_x + inner_w / 2.0
        cy = inner_y + (inner_h - 60) / 2.0

        box_w = min(460.0, inner_w * 0.62)
        box_h = min(330.0, inner_h * 0.62)
        frame = QRectF(cx - box_w / 2.0, cy - box_h / 2.0, box_w, box_h)

        # Crosshair guide lines
        guide_pen = QPen(QColor("#CFC8B8"), 1.0, Qt.SolidLine)
        painter.setPen(guide_pen)
        painter.drawLine(QPointF(cx, frame.top() - 18), QPointF(cx, frame.top() + 14))
        painter.drawLine(QPointF(cx, frame.bottom() - 14), QPointF(cx, frame.bottom() + 18))
        painter.drawLine(QPointF(frame.left() - 18, cy), QPointF(frame.left() + 14, cy))
        painter.drawLine(QPointF(frame.right() - 14, cy), QPointF(frame.right() + 18, cy))

        # Dashed viewfinder rectangle
        dash_pen = QPen(QColor("#C6BEB0"), 1.2, Qt.DashLine)
        dash_pen.setDashPattern([5, 5])
        painter.setPen(dash_pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(frame)

        # Corner L-ticks
        corner_pen = QPen(QColor("#B0A899"), 1.6)
        painter.setPen(corner_pen)
        tick = 14.0
        for sx, sy, dx, dy in (
            (frame.left(), frame.top(), 1, 1),
            (frame.right(), frame.top(), -1, 1),
            (frame.left(), frame.bottom(), 1, -1),
            (frame.right(), frame.bottom(), -1, -1),
        ):
            painter.drawLine(QPointF(sx, sy), QPointF(sx + dx * tick, sy))
            painter.drawLine(QPointF(sx, sy), QPointF(sx, sy + dy * tick))

        # Brand icon
        if self._empty_logo is not None:
            icon_sz = 82.0
            logo_rect = QRectF(cx - icon_sz / 2.0, cy - 96.0, icon_sz, icon_sz)
            painter.drawPixmap(logo_rect.toRect(), self._empty_logo)

        # Primary & secondary empty copy
        ui_family = "Microsoft YaHei UI" if is_chinese() else "Segoe UI"
        title_font = QFont(ui_family, 13)
        title_font.setWeight(QFont.DemiBold)
        painter.setFont(title_font)
        painter.setPen(QColor(INK_PRIMARY))
        painter.drawText(
            QRectF(frame.left(), cy + 6.0, frame.width(), 28.0),
            Qt.AlignCenter,
            tr("canvas.empty_title"),
        )

        sub_font = QFont(ui_family, 9)
        painter.setFont(sub_font)
        painter.setPen(QColor(INK_SECONDARY))
        painter.drawText(
            QRectF(frame.left(), cy + 34.0, frame.width(), 22.0),
            Qt.AlignCenter,
            tr("canvas.empty_subtitle"),
        )
        painter.restore()

    def _draw_rulers(self, painter: QPainter, has_image: bool) -> None:
        painter.save()
        w = self.width()
        h = self.height()

        # Ruler backgrounds
        painter.fillRect(QRectF(0, 0, w, RULER_TOP_H), QColor(BG_CANVAS))
        painter.fillRect(QRectF(0, 0, RULER_LEFT_W, h), QColor(BG_CANVAS))

        hairline = QPen(QColor(BORDER_HAIRLINE), 1.0)
        painter.setPen(hairline)
        painter.drawLine(QPointF(RULER_LEFT_W, RULER_TOP_H), QPointF(w, RULER_TOP_H))
        painter.drawLine(QPointF(RULER_LEFT_W, RULER_TOP_H), QPointF(RULER_LEFT_W, h))

        mono_font = QFont("Consolas", 8)
        painter.setFont(mono_font)
        tick_pen = QPen(QColor(BORDER_STRONG), 1.0)
        text_color = QColor(INK_SECONDARY)

        if has_image and self._image is not None:
            img_w = self._image.width()
            img_h = self._image.height()
            zoom = max(self._zoom, 0.05)

            # Choose readable major step so labels are >= 55px apart
            major = 100
            for candidate in (20, 50, 100, 200, 500, 1000, 2000):
                if candidate * zoom >= 56:
                    major = candidate
                    break
            minor = max(5, major // 5)

            # Top horizontal ruler
            px = 0
            while px <= img_w:
                cx = self._offset.x() + px * zoom
                if cx > w:
                    break
                if cx >= RULER_LEFT_W:
                    is_major = (px % major == 0)
                    tick_h = 8 if is_major else 4
                    painter.setPen(tick_pen)
                    painter.drawLine(QPointF(cx, RULER_TOP_H - tick_h), QPointF(cx, RULER_TOP_H))
                    if is_major:
                        painter.setPen(text_color)
                        painter.drawText(
                            QRectF(cx + 3, 2, 48, RULER_TOP_H - 6),
                            Qt.AlignLeft | Qt.AlignVCenter,
                            str(px),
                        )
                px += minor

            # Left vertical ruler
            py = 0
            while py <= img_h:
                cy = self._offset.y() + py * zoom
                if cy > h:
                    break
                if cy >= RULER_TOP_H:
                    is_major = (py % major == 0)
                    tick_w = 8 if is_major else 4
                    painter.setPen(tick_pen)
                    painter.drawLine(QPointF(RULER_LEFT_W - tick_w, cy), QPointF(RULER_LEFT_W, cy))
                    if is_major:
                        painter.setPen(text_color)
                        painter.drawText(
                            QRectF(2, cy + 2, RULER_LEFT_W - 6, 14),
                            Qt.AlignLeft | Qt.AlignTop,
                            str(py),
                        )
                py += minor
        else:
            # Clean reference ticks (0..300) matching empty-state blueprint
            span_x = max(1, w - RULER_LEFT_W)
            span_y = max(1, h - RULER_TOP_H)
            for idx in range(0, 35):
                val = idx * 10
                cx = RULER_LEFT_W + (val / 350.0) * span_x
                is_major = (val % 100 == 0)
                tick_h = 8 if is_major else (5 if val % 50 == 0 else 3)
                painter.setPen(tick_pen)
                painter.drawLine(QPointF(cx, RULER_TOP_H - tick_h), QPointF(cx, RULER_TOP_H))
                if is_major:
                    painter.setPen(text_color)
                    painter.drawText(
                        QRectF(cx + 3, 2, 40, RULER_TOP_H - 6),
                        Qt.AlignLeft | Qt.AlignVCenter,
                        str(val),
                    )
            for idx in range(0, 35):
                val = idx * 10
                cy = RULER_TOP_H + (val / 350.0) * span_y
                is_major = (val % 100 == 0)
                tick_w = 8 if is_major else (5 if val % 50 == 0 else 3)
                painter.setPen(tick_pen)
                painter.drawLine(QPointF(RULER_LEFT_W - tick_w, cy), QPointF(RULER_LEFT_W, cy))
                if is_major:
                    painter.setPen(text_color)
                    painter.drawText(
                        QRectF(2, cy + 2, RULER_LEFT_W - 6, 14),
                        Qt.AlignLeft | Qt.AlignTop,
                        str(val),
                    )

        # Corner origin box
        painter.fillRect(QRectF(0, 0, RULER_LEFT_W, RULER_TOP_H), QColor(BG_CANVAS))
        painter.setPen(hairline)
        painter.drawLine(QPointF(RULER_LEFT_W, 0), QPointF(RULER_LEFT_W, RULER_TOP_H))
        painter.drawLine(QPointF(0, RULER_TOP_H), QPointF(RULER_LEFT_W, RULER_TOP_H))
        painter.restore()

    def _draw_image(self, painter: QPainter):
        source_rect = QRectF(0, 0, self._image.width(), self._image.height())
        painter.drawImage(self._image_rect, self._image, source_rect)

    def _draw_sam_click_overlay(self, painter: QPainter) -> None:
        painter.save()
        if self._sam_preview_polygon and len(self._sam_preview_polygon) >= 3:
            path = self._polygon_to_canvas_path(self._sam_preview_polygon)
            if not path.isEmpty():
                painter.fillPath(path, QColor(45, 106, 79, 55))
                pen = QPen(QColor(ACCENT_JADE), 2, Qt.DashLine)
                painter.setPen(pen)
                painter.setBrush(Qt.NoBrush)
                painter.drawPath(path)
        painter.setPen(Qt.NoPen)
        for x, y, label in self._sam_points:
            pt = self._image_to_canvas_coords(x, y)
            color = QColor(ACCENT_JADE) if int(label) == 1 else QColor(ACCENT_CINNABAR)
            painter.setBrush(QBrush(color))
            painter.drawEllipse(pt, 4.5, 4.5)
        painter.restore()

    def _draw_annotations(self, painter: QPainter):
        for ann in self._annotations:
            if not ann.visible:
                continue

            polygon = self._display_polygon(ann)
            bbox = (
                yolo_bbox_from_polygon(polygon)
                if polygon and self._dragging_vertex and self._dragging_vertex[0] == ann.id
                else ann.bbox
            )

            canvas_rect = self._image_to_canvas_rect(bbox)
            if canvas_rect.isEmpty():
                continue

            color = self._get_class_color(ann.class_id)
            is_selected = ann.id in self._selected_ids or ann.id == self._hovered_annotation_id
            kind = resolved_kind(ann)

            pen_width = 2.6 if is_selected else 1.8
            pen = QPen(QColor(*color), pen_width)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            if should_draw_aabb(kind):
                if is_selected:
                    painter.fillRect(canvas_rect, QColor(*color, 26))
                painter.drawRect(canvas_rect)

            if kind == "obb":
                corners = obb_corners(ann)
                if corners:
                    path = self._polygon_to_canvas_path(corners)
                    if not path.isEmpty():
                        painter.fillPath(path, QColor(*color, 45))
                        painter.drawPath(path)
            elif polygon:
                if not (
                    self._tool == Tool.SAM_CLICK
                    and self._sam_bound_id == ann.id
                    and self._sam_preview_polygon
                ):
                    path = self._polygon_to_canvas_path(polygon)
                    if not path.isEmpty():
                        painter.fillPath(path, QColor(*color, 48))
                        painter.drawPath(path)

            if kind == "pose":
                self._draw_keypoints(painter, getattr(ann, "keypoints", None), color)

            self._draw_annotation_label(painter, canvas_rect, ann, color)

            if (
                self._tool == Tool.SELECT
                and is_selected
                and len(self._selected_ids) == 1
                and polygon
                and len(polygon) >= 3
            ):
                highlight = None
                if self._highlighted_vertex and self._highlighted_vertex[0] == ann.id:
                    highlight = self._highlighted_vertex[1]
                self._draw_vertex_handles(painter, polygon, color, highlight)

    def _draw_detection_overlays(self, painter: QPainter):
        detect_colors = [
            (200, 62, 43),
            (45, 106, 79),
            (38, 92, 138),
            (180, 105, 14),
            (118, 75, 138),
        ]
        for idx, item in enumerate(self._detection_overlays):
            score = float(getattr(item, "score", 0.0))
            if score < self._detection_score_filter:
                continue
            bbox = getattr(item, "bbox", None)
            if not isinstance(bbox, tuple) or len(bbox) != 4:
                continue
            canvas_rect = self._image_to_canvas_rect(bbox)
            if canvas_rect.isEmpty():
                continue
            color = detect_colors[idx % len(detect_colors)]
            pen = QPen(QColor(*color), 2, Qt.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(canvas_rect)

            class_name = getattr(item, "class_name", "?")
            label_text = f"{class_name} {score:.2f}"
            font = QFont("Segoe UI", 9)
            font.setBold(True)
            painter.setFont(font)
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(label_text) + 10
            th = fm.height() + 4
            ly = max(RULER_TOP_H + 1, canvas_rect.top() - th - 1)
            label_rect = QRectF(canvas_rect.left(), ly, tw, th)
            painter.setBrush(QBrush(QColor(*color, 235)))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(label_rect, 3.0, 3.0)
            painter.setPen(QColor("#FFFFFF"))
            painter.drawText(label_rect, Qt.AlignCenter, label_text)

    def _draw_keypoints(self, painter: QPainter, keypoints, color: Tuple[int, int, int]) -> None:
        items = keypoint_draw_items(keypoints)
        if not items:
            return
        radius = keypoint_radius_px(self._zoom)
        painter.save()
        for x, y, style in items:
            pt = self._image_to_canvas_coords(x, y)
            painter.setPen(QPen(QColor(*color), 1.4))
            if style == "hollow":
                painter.setBrush(QBrush(QColor("#FFFFFF")))
            else:
                painter.setBrush(QBrush(QColor(*color)))
            painter.drawEllipse(pt, radius, radius)
        painter.restore()

    def _polygon_to_canvas_points(self, polygon: list[tuple[float, float]]) -> list[QPointF]:
        return [self._image_to_canvas_coords(x, y) for x, y in polygon]

    def _polygon_to_canvas_path(self, polygon: list[tuple[float, float]]) -> QPainterPath:
        path = QPainterPath()
        polygon_points = self._polygon_to_canvas_points(polygon)
        if not polygon_points:
            return path
        path.moveTo(polygon_points[0])
        for point in polygon_points[1:]:
            path.lineTo(point)
        path.closeSubpath()
        return path

    def _draw_annotation_label(
        self, painter: QPainter, canvas_rect: QRectF, ann, color: Tuple[int, int, int]
    ):
        try:
            class_name = self._class_names.get(ann.class_id, f"Class {ann.class_id}")
            label_text = f"{class_name}"
            if ann.confidence < 1.0:
                label_text += f" {ann.confidence:.2f}"

            font = QFont("Segoe UI", 9)
            font.setBold(True)
            painter.setFont(font)
            fm = painter.fontMetrics()
            text_width = fm.horizontalAdvance(label_text)
            text_height = fm.height()

            pad_x, pad_y = 5, 2
            label_height = text_height + pad_y * 2
            label_width = text_width + pad_x * 2

            # Editorial pill tag sitting cleanly above top-left (or inside if near edge)
            label_x = canvas_rect.left()
            label_y = canvas_rect.top() - label_height - 1
            if label_y < max(float(RULER_TOP_H), self._image_rect.top()):
                label_y = canvas_rect.top() + 1
            if label_x + label_width > max(canvas_rect.right(), self._image_rect.right()):
                label_x = max(self._image_rect.left(), canvas_rect.right() - label_width)

            bg_rect = QRectF(label_x, label_y, label_width, label_height)
            painter.setBrush(QBrush(QColor(*color, 235)))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(bg_rect, 3.0, 3.0)

            painter.setPen(QColor("#FFFFFF"))
            painter.drawText(bg_rect, Qt.AlignCenter, label_text)
        except (TypeError, ValueError, AttributeError):
            pass

    def _draw_creating_bbox(self, painter: QPainter):
        if not self._creating:
            return
        rect = QRectF(self._create_start_pos, self._create_current_pos).normalized()
        if rect.width() < 5 or rect.height() < 5:
            return

        color = self._get_class_color(self._selected_class_id)
        pen = QPen(QColor(*color), 2, Qt.DashLine)
        painter.setPen(pen)
        painter.setBrush(QBrush(QColor(*color, 24)))
        painter.drawRect(rect)

        size_text = f"{int(rect.width())}×{int(rect.height())}"
        painter.setFont(QFont("Consolas", 9))
        fm = painter.fontMetrics()
        pill = QRectF(rect.x(), max(RULER_TOP_H + 2, rect.y() - 20), fm.horizontalAdvance(size_text) + 10, 18)
        painter.setBrush(QBrush(QColor(*color, 225)))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(pill, 3.0, 3.0)
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(pill, Qt.AlignCenter, size_text)

    def _draw_polygon_preview(self, painter: QPainter):
        painter.save()
        pen = QPen(QColor(ACCENT_CINNABAR), 2)
        painter.setPen(pen)
        path = self._build_polygon_preview_path(self._polygon_vertices)
        painter.drawPath(path)

        if self._polygon_preview_pos and self._polygon_vertices:
            last_vertex = self._polygon_vertices[-1]
            last_canvas = self._image_to_canvas_coords(last_vertex[0], last_vertex[1])
            preview_pen = QPen(QColor(ACCENT_CINNABAR), 1.5, Qt.DashLine)
            painter.setPen(preview_pen)
            painter.drawLine(last_canvas, self._polygon_preview_pos)

        painter.setPen(QPen(QColor("#FFFFFF"), 1))
        painter.setBrush(QBrush(QColor(ACCENT_CINNABAR)))
        for v in self._polygon_vertices:
            pt = self._image_to_canvas_coords(v[0], v[1])
            painter.drawEllipse(pt, 3.5, 3.5)
        painter.restore()

    def _draw_vertex_handles(
        self,
        painter: QPainter,
        polygon: list[tuple[float, float]],
        color: Tuple[int, int, int],
        highlight_index: Optional[int],
    ) -> None:
        painter.save()
        points = self._polygon_to_canvas_points(polygon)
        for i, pt in enumerate(points):
            radius = 5.0 if i == highlight_index else 4.0
            painter.setPen(QPen(QColor(*color), 1.5))
            if i == highlight_index:
                painter.setBrush(QBrush(QColor(*color)))
            else:
                painter.setBrush(QBrush(QColor("#FFFFFF")))
            painter.drawEllipse(pt, radius, radius)
        painter.restore()

    def _get_class_color(self, class_id: int) -> Tuple[int, int, int]:
        resolved_class_id = coerce_class_id(class_id)
        if resolved_class_id is None:
            return self.CLASS_COLORS[0]
        idx = resolved_class_id % len(self.CLASS_COLORS)
        return self.CLASS_COLORS[idx]

    # ==================== Coordinate Conversion ====================

    def _canvas_to_image_coords(self, canvas_pos: QPointF) -> Tuple[float, float]:
        if self._image is None:
            return 0.0, 0.0
        x = (canvas_pos.x() - self._offset.x()) / self._zoom
        y = (canvas_pos.y() - self._offset.y()) / self._zoom
        norm_x = max(0.0, min(1.0, x / self._image.width()))
        norm_y = max(0.0, min(1.0, y / self._image.height()))
        return norm_x, norm_y

    def _image_to_canvas_coords(self, norm_x: float, norm_y: float) -> QPointF:
        if self._image is None:
            return QPointF()
        pixel_x = norm_x * self._image.width() * self._zoom
        pixel_y = norm_y * self._image.height() * self._zoom
        return QPointF(pixel_x + self._offset.x(), pixel_y + self._offset.y())

    def _image_to_canvas_rect(self, bbox: tuple) -> QRectF:
        try:
            if not bbox or len(bbox) != 4:
                return QRectF()
            x_center, y_center, w, h = bbox
            x1 = x_center - w / 2
            y1 = y_center - h / 2
            x2 = x_center + w / 2
            y2 = y_center + h / 2
            return QRectF(
                self._image_to_canvas_coords(x1, y1),
                self._image_to_canvas_coords(x2, y2),
            ).normalized()
        except (TypeError, ValueError, AttributeError):
            return QRectF()

    def _canvas_to_yolo_bbox(
        self, start_pos: QPointF, end_pos: QPointF
    ) -> Tuple[float, float, float, float]:
        x1, y1 = self._canvas_to_image_coords(start_pos)
        x2, y2 = self._canvas_to_image_coords(end_pos)
        x_min, x_max = min(x1, x2), max(x1, x2)
        y_min, y_max = min(y1, y2), max(y1, y2)
        return ((x_min + x_max) / 2, (y_min + y_max) / 2, x_max - x_min, y_max - y_min)

    # ==================== Mouse & Wheel Events ====================

    def _emit_sam_click(self, pos: QPointF, label: int) -> None:
        if self._image is None or not self._image_rect.contains(pos):
            return
        x_norm, y_norm = self._canvas_to_image_coords(pos)
        self.sam_click_at.emit(x_norm, y_norm, int(label))

    def mousePressEvent(self, event: QMouseEvent):
        if self._image is None:
            return
        self.setFocus(Qt.MouseFocusReason)
        pos = event.position()

        if event.button() == Qt.MiddleButton:
            self._panning = True
            self._last_pan_pos = pos
            self.setCursor(Qt.ClosedHandCursor)
            return

        if event.button() == Qt.LeftButton:
            if self._tool == Tool.SELECT:
                self._handle_select_press(pos)
            elif self._tool == Tool.RECTANGLE:
                self._handle_rectangle_press(pos)
            elif self._tool == Tool.ERASER:
                self._handle_eraser_press(pos)
            elif self._tool == Tool.POLYGON:
                self._handle_polygon_press(pos)
            elif self._tool == Tool.SAM_CLICK:
                label = 0 if event.modifiers() & Qt.AltModifier else 1
                self._emit_sam_click(pos, label)
        elif event.button() == Qt.RightButton and self._tool == Tool.POLYGON:
            if len(self._polygon_vertices) >= 3:
                self._finish_polygon()
        elif event.button() == Qt.RightButton and self._tool == Tool.SAM_CLICK:
            self._emit_sam_click(pos, 0)

    def mouseMoveEvent(self, event: QMouseEvent):
        if self._image is None:
            return
        pos = event.position()

        if self._dragging_vertex is not None:
            self._update_vertex_drag(pos)
            return

        if self._panning:
            delta = pos - self._last_pan_pos
            self._offset += delta
            self._image_rect.translate(delta)
            self._last_pan_pos = pos
            self.update()
            return

        if not self._dragging and not self._creating:
            self._update_hover_annotation(pos)
            self.update()

        if self._creating and self._tool == Tool.RECTANGLE:
            self._create_current_pos = pos
            self.update()
        elif self._tool == Tool.POLYGON and self._polygon_vertices:
            self._polygon_preview_pos = pos
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent):
        if self._image is None:
            return
        pos = event.position()

        if self._panning and event.button() == Qt.MiddleButton:
            self._panning = False
            self.setCursor(Qt.ArrowCursor)
            return

        if self._dragging_vertex is not None and event.button() == Qt.LeftButton:
            self._commit_vertex_drag()
            return

        if self._creating and event.button() == Qt.LeftButton:
            self._handle_rectangle_release(pos)
            return

    def wheelEvent(self, event):
        if self._image is None:
            return
        delta = event.angleDelta().y()
        zoom_factor = 1.1 if delta > 0 else 0.9
        new_zoom = max(0.1, min(self._zoom * zoom_factor, 10.0))

        mouse_pos = event.position()
        mouse_in_img = (
            (mouse_pos.x() - self._offset.x()) / self._zoom,
            (mouse_pos.y() - self._offset.y()) / self._zoom,
        )
        self._zoom = new_zoom

        img_w = self._image.width() * self._zoom
        img_h = self._image.height() * self._zoom
        avail_w = max(1, self.width() - RULER_LEFT_W)
        avail_h = max(1, self.height() - RULER_TOP_H)

        if img_w <= avail_w and img_h <= avail_h:
            self._fit_image_to_view()
        else:
            self._offset.setX(mouse_pos.x() - mouse_in_img[0] * self._zoom)
            self._offset.setY(mouse_pos.y() - mouse_in_img[1] * self._zoom)
            self._image_rect = QRectF(self._offset.x(), self._offset.y(), img_w, img_h)

        self.zoom_changed.emit(self._zoom)
        self.update()

    def mouseDoubleClickEvent(self, event: QMouseEvent):
        if self._image is None or event.button() != Qt.LeftButton:
            return
        if self._tool != Tool.SELECT:
            return
        self._cancel_vertex_drag()
        self._try_insert_vertex(event.position())

    # ==================== Tool Handlers ====================

    def _handle_select_press(self, pos: QPointF):
        if self._try_begin_vertex_drag(pos):
            return
        ann_id = self._find_annotation_at(pos)
        if ann_id is not None:
            self.annotation_selected.emit(ann_id)
            self._hovered_annotation_id = ann_id
        else:
            self.annotation_selected.emit(-1)
            self._hovered_annotation_id = None
            self._highlighted_vertex = None
        self.update()

    def _handle_rectangle_press(self, pos: QPointF):
        if not self._image_rect.contains(pos):
            return
        if self._selected_class_id is None:
            self.class_required_for_tool.emit(Tool.RECTANGLE.value)
            return
        self._creating = True
        self._create_start_pos = pos
        self._create_current_pos = pos

    def _handle_rectangle_release(self, pos: QPointF):
        if not self._creating:
            return
        self._creating = False
        bbox = self._canvas_to_yolo_bbox(self._create_start_pos, pos)
        if bbox[2] < 0.01 or bbox[3] < 0.01:
            return
        if self._selected_class_id is None:
            QMessageBox.warning(self, tr("common.tip"), tr("canvas.need_class_msg"))
            return
        self.annotation_created.emit(self._selected_class_id, bbox)
        self.update()

    def _handle_eraser_press(self, pos: QPointF):
        ann_id = self._find_annotation_at(pos)
        if ann_id is not None:
            self.annotation_deleted.emit(ann_id)
            self._hovered_annotation_id = None
            self._refresh_annotations()
            self.update()

    def _handle_polygon_press(self, pos: QPointF):
        if not self._image_rect.contains(pos):
            return
        ann_id = self._find_annotation_at(pos)
        if ann_id is not None and not self._polygon_vertices:
            self.annotation_selected.emit(ann_id)
            return
        if self._selected_class_id is None and not self._polygon_vertices:
            self.class_required_for_tool.emit(Tool.POLYGON.value)
            return
        norm_x, norm_y = self._canvas_to_image_coords(pos)
        self._polygon_vertices.append((norm_x, norm_y))
        self.update()

    def _finish_polygon(self):
        if len(self._polygon_vertices) < 3:
            self._cancel_polygon()
            return
        vertices = list(self._polygon_vertices)
        bbox = yolo_bbox_from_polygon(vertices)
        if self._selected_class_id is None:
            QMessageBox.warning(self, tr("common.tip"), tr("canvas.need_class_msg"))
            self._cancel_polygon()
            return
        self.polygon_created.emit(self._selected_class_id, bbox, vertices)
        self._polygon_vertices.clear()
        self._polygon_preview_pos = None
        self.update()

    def _cancel_polygon(self):
        self._polygon_vertices.clear()
        self._polygon_preview_pos = None
        self.update()

    def _build_polygon_preview_path(self, vertices: list) -> QPainterPath:
        path = QPainterPath()
        if not vertices:
            return path
        canvas_points = self._polygon_to_canvas_points(vertices)
        path.moveTo(canvas_points[0])
        for pt in canvas_points[1:]:
            path.lineTo(pt)
        return path

    def _sync_annotations(self) -> list:
        if self._get_annotations_callback:
            self._annotations = self._get_annotations_callback()
        return self._annotations

    def _display_polygon(self, ann) -> list | None:
        if (
            self._dragging_vertex
            and self._dragging_vertex[0] == ann.id
            and self._vertex_drag_polygon is not None
        ):
            return self._vertex_drag_polygon
        return ann.polygon

    def _selected_polygon_ann(self):
        if self._tool != Tool.SELECT or len(self._selected_ids) != 1:
            return None
        self._sync_annotations()
        ann_id = next(iter(self._selected_ids))
        for ann in self._annotations:
            if ann.id == ann_id and ann.visible and ann.polygon and len(ann.polygon) >= 3:
                return ann
        return None

    def _try_begin_vertex_drag(self, pos: QPointF) -> bool:
        ann = self._selected_polygon_ann()
        if ann is None:
            return False
        verts = self._polygon_to_canvas_points(ann.polygon)
        index = vertex_hit_index(verts, pos, HIT_RADIUS_PX)
        if index is None:
            return False
        self._dragging = True
        self._dragging_vertex = (ann.id, index)
        self._vertex_drag_origin = [(float(x), float(y)) for x, y in ann.polygon]
        self._vertex_drag_polygon = list(self._vertex_drag_origin)
        self._highlighted_vertex = (ann.id, index)
        self.setCursor(Qt.SizeAllCursor)
        self.update()
        return True

    def _update_vertex_drag(self, pos: QPointF) -> None:
        if self._dragging_vertex is None or self._vertex_drag_polygon is None:
            return
        _, index = self._dragging_vertex
        nx, ny = self._canvas_to_image_coords(pos)
        polygon = list(self._vertex_drag_polygon)
        polygon[index] = (nx, ny)
        self._vertex_drag_polygon = polygon
        self.update()

    def _commit_vertex_drag(self) -> None:
        if self._dragging_vertex is None or self._vertex_drag_polygon is None:
            self._cancel_vertex_drag()
            return
        ann_id, index = self._dragging_vertex
        polygon = [(float(x), float(y)) for x, y in self._vertex_drag_polygon]
        origin = self._vertex_drag_origin or []
        self._dragging = False
        self._dragging_vertex = None
        self._vertex_drag_polygon = None
        self._vertex_drag_origin = None
        self._highlighted_vertex = (ann_id, index)
        if polygon != origin:
            self.polygon_edited.emit(ann_id, polygon, yolo_bbox_from_polygon(polygon))
        self.update()

    def _cancel_vertex_drag(self) -> None:
        self._dragging = False
        self._dragging_vertex = None
        self._vertex_drag_polygon = None
        self._vertex_drag_origin = None
        self.update()

    def _try_insert_vertex(self, pos: QPointF) -> bool:
        ann = self._selected_polygon_ann()
        if ann is None:
            return False
        verts = self._polygon_to_canvas_points(ann.polygon)
        if vertex_hit_index(verts, pos, HIT_RADIUS_PX) is not None:
            return False
        hit = edge_hit_insert(verts, pos, HIT_RADIUS_PX)
        if hit is None:
            return False
        index, canvas_pt = hit
        nx, ny = self._canvas_to_image_coords(canvas_pt)
        polygon = [(float(x), float(y)) for x, y in ann.polygon]
        polygon.insert(index + 1, (nx, ny))
        self._highlighted_vertex = (ann.id, index + 1)
        self.polygon_edited.emit(ann.id, polygon, yolo_bbox_from_polygon(polygon))
        self.update()
        return True

    def try_delete_highlighted_vertex(self) -> bool:
        if self._tool != Tool.SELECT or self._highlighted_vertex is None:
            return False
        ann = self._selected_polygon_ann()
        if ann is None or ann.id != self._highlighted_vertex[0]:
            return False
        if len(ann.polygon) <= 3:
            return True
        index = self._highlighted_vertex[1]
        if index < 0 or index >= len(ann.polygon):
            return True
        polygon = [(float(x), float(y)) for i, (x, y) in enumerate(ann.polygon) if i != index]
        new_index = min(index, len(polygon) - 1)
        self._highlighted_vertex = (ann.id, new_index)
        self.polygon_edited.emit(ann.id, polygon, yolo_bbox_from_polygon(polygon))
        self.update()
        return True

    def _find_annotation_at(self, pos: QPointF) -> Optional[int]:
        for ann in reversed(self._annotations):
            if not ann.visible:
                continue
            canvas_rect = self._image_to_canvas_rect(ann.bbox)
            if canvas_rect.contains(pos) or canvas_rect.adjusted(-5, -5, 5, 5).contains(pos):
                return ann.id
        return None

    def _update_hover_annotation(self, pos: QPointF):
        ann = self._selected_polygon_ann()
        if ann is not None:
            verts = self._polygon_to_canvas_points(ann.polygon)
            index = vertex_hit_index(verts, pos, HIT_RADIUS_PX)
            if index is not None:
                self._highlighted_vertex = (ann.id, index)
                self._hovered_annotation_id = ann.id
                self.setCursor(Qt.SizeAllCursor)
                return
        if self._highlighted_vertex is not None and (
            ann is None or self._highlighted_vertex[0] != (ann.id if ann else None)
        ):
            self._highlighted_vertex = None

        ann_id = self._find_annotation_at(pos)
        if ann_id != self._hovered_annotation_id:
            self._hovered_annotation_id = ann_id
            if ann_id is not None:
                if self._tool == Tool.SELECT:
                    self.setCursor(Qt.PointingHandCursor)
                elif self._tool == Tool.ERASER:
                    self.setCursor(Qt.CrossCursor)
                else:
                    self.setCursor(Qt.ArrowCursor)
            else:
                self.setCursor(Qt.ArrowCursor)

    def _reset_interaction_state(self):
        self._dragging = False
        self._creating = False
        self._panning = False
        self._hovered_annotation_id = None
        self._dragging_vertex = None
        self._vertex_drag_polygon = None
        self._vertex_drag_origin = None
        self._highlighted_vertex = None
        self._sam_points = []
        self._sam_preview_polygon = None
        self._sam_bound_id = None
        self._polygon_vertices.clear()
        self._polygon_preview_pos = None
        self.setCursor(Qt.ArrowCursor)

    def keyPressEvent(self, event):
        if self._tool == Tool.SAM_CLICK and event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.sam_confirm_requested.emit()
            event.accept()
            return
        if self._tool == Tool.POLYGON:
            if event.key() == Qt.Key_Escape:
                self._cancel_polygon()
            elif event.key() == Qt.Key_Backspace and self._polygon_vertices:
                self._polygon_vertices.pop()
                self.update()
            elif event.key() in (Qt.Key_Return, Qt.Key_Enter):
                if len(self._polygon_vertices) >= 3:
                    self._finish_polygon()
        super().keyPressEvent(event)
