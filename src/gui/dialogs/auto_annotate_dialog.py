"""批量自动标注对话框 - 使用 GroundingDINO 模型处理多张图片"""
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtCore import QRectF, Qt, Signal, QThread, QObject
from PySide6.QtGui import QBrush, QColor, QImage, QPainter
from pathlib import Path
from typing import List, Tuple, Optional, TYPE_CHECKING, Dict
import cv2
import numpy as np
import random
import logging

# 导入提示词增强器
from ..i18n import tr
from ..utils.prompt_enhancer import PromptEnhancer
from ..utils.split_utils import allocate_split_counts

# 导入统一标注处理模块（兼容 src.gui.* 运行与 tests 的 gui.* 导入）
try:
    from ...utils.annotation_processor import (
        process_raw_detections,
        YOLOAnnotationValidator,
        is_normalized_coords,
        xyxy_to_yolo
    )
except ImportError:
    from utils.annotation_processor import (
        process_raw_detections,
        YOLOAnnotationValidator,
        is_normalized_coords,
        xyxy_to_yolo
    )
from ..models.auto_annotation_result import AutoAnnotationResult
from ..models.detector_protocol import (
    UNMATCHED_CREATE,
    UNMATCHED_SKIP,
    filter_detections_by_project_classes,
    resolve_detector_handle,
)
from ..components.floating_ai_bar import ToggleSwitch
from ..styles.theme_tokens import (
    ACCENT_CINNABAR,
    ACCENT_CINNABAR_TINT,
    ACCENT_JADE,
    ACCENT_JADE_TINT,
    BADGE_TEST,
    BG_CARD,
    BG_PAPER,
    BG_PAPER_ACTIVE,
    BORDER_HAIRLINE,
    BORDER_STRONG,
    FONT_MONO,
    INK_PRIMARY,
    INK_SECONDARY,
)
from .dialog_chrome import (
    apply_dialog_chrome,
    make_hairline,
    make_notice_banner,
    make_pill_badge,
    set_button_role,
)

BG_PARCHMENT = "#EDE8DD"
BG_LOG_RECESSED = "#E8E2D5"


class _SplitRatioBar(QWidget):
    """Proportional 3-segment dataset split bar (Train / Val / Test)."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedHeight(8)
        self._train = 80
        self._val = 10
        self._test = 10

    def set_ratios(self, train: int, val: int, test: int) -> None:
        self._train = max(0, int(train))
        self._val = max(0, int(val))
        self._test = max(0, int(test))
        self.update()

    def paintEvent(self, event) -> None:
        _ = event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w = float(self.width())
        h = float(self.height())
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor(BG_PAPER_ACTIVE)))
        painter.drawRoundedRect(QRectF(0, 0, w, h), 4.0, 4.0)

        total = self._train + self._val + self._test
        if total <= 0:
            painter.end()
            return

        segments = [
            (self._train, ACCENT_JADE),
            (self._val, ACCENT_CINNABAR),
            (self._test, BADGE_TEST),
        ]
        active = [(v, c) for v, c in segments if v > 0]
        gap = 2.0
        usable_w = max(0.0, w - gap * max(0, len(active) - 1))
        x = 0.0
        for idx, (val, color) in enumerate(active):
            seg_w = usable_w * (val / total)
            if idx == len(active) - 1:
                seg_w = max(0.0, w - x)
            painter.setBrush(QBrush(QColor(color)))
            painter.drawRoundedRect(QRectF(x, 0.0, seg_w, h), 3.0, 3.0)
            x += seg_w + gap
        painter.end()


def _make_section_heading(num: str, title: str, parent: QWidget | None = None) -> QWidget:
    row_w = QWidget(parent)
    row_w.setStyleSheet("background: transparent;")
    row = QHBoxLayout(row_w)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(8)
    bar = QFrame(row_w)
    bar.setFixedSize(3, 14)
    bar.setStyleSheet(f"background-color: {ACCENT_CINNABAR}; border-radius: 1px;")
    lbl = QLabel(f"{num}  {title}", row_w)
    lbl.setStyleSheet(
        f"color: {INK_PRIMARY}; font-size: 12.5px; font-weight: 700; background: transparent;"
    )
    row.addWidget(bar)
    row.addWidget(lbl)
    row.addStretch(1)
    return row_w


def _make_threshold_cell(
    title: str,
    hint: str,
    min_v: int,
    max_v: int,
    value: int,
    tooltip: str,
    parent: QWidget,
) -> tuple[QWidget, QSlider]:
    cell = QWidget(parent)
    cell.setStyleSheet("background: transparent;")
    col = QVBoxLayout(cell)
    col.setContentsMargins(0, 0, 0, 0)
    col.setSpacing(4)

    top = QHBoxLayout()
    top.setContentsMargins(0, 0, 0, 0)
    top.setSpacing(6)
    name_lbl = QLabel(title, cell)
    name_lbl.setStyleSheet(
        f"color: {INK_PRIMARY}; font-size: 12px; font-weight: 600; background: transparent;"
    )
    hint_pill = QLabel(hint, cell)
    hint_pill.setStyleSheet(
        f"background-color: {BG_PAPER}; color: {INK_SECONDARY}; "
        f"border: 1px solid {BORDER_HAIRLINE}; border-radius: 8px; "
        f"padding: 1px 7px; font-size: 10.5px;"
    )
    top.addWidget(name_lbl)
    top.addStretch(1)
    top.addWidget(hint_pill)
    col.addLayout(top)

    bot = QHBoxLayout()
    bot.setContentsMargins(0, 0, 0, 0)
    bot.setSpacing(8)
    val_lbl = QLabel(f"{value}%", cell)
    val_lbl.setFixedWidth(40)
    val_lbl.setStyleSheet(
        f"color: {ACCENT_CINNABAR}; font-family: {FONT_MONO}; "
        f"font-size: 13px; font-weight: 700; background: transparent;"
    )
    slider = QSlider(Qt.Horizontal, cell)
    slider.setRange(min_v, max_v)
    slider.setValue(value)
    slider.setSingleStep(5)
    slider.setPageStep(10)
    slider.setCursor(Qt.PointingHandCursor)
    slider.setToolTip(tooltip)
    slider.valueChanged.connect(lambda v, lbl=val_lbl: lbl.setText(f"{v}%"))
    bot.addWidget(val_lbl)
    bot.addWidget(slider, stretch=1)
    col.addLayout(bot)
    return cell, slider

# 配置日志
logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ..models.grounding_dino_model import GroundingDINOModel
    from ..models.sam3_model import SAM3Model


def _apply_class_policy(annotations, project_class_names, unmatched):
    if not project_class_names:
        return list(annotations)
    return filter_detections_by_project_classes(
        annotations,
        project_class_names,
        unmatched=unmatched,
    )


def _class_names_from_prompt(prompt: str) -> List[str]:
    from ..models.grounding_dino_model import GroundingDINOModel

    return [name.lower() for name in GroundingDINOModel._parse_prompt_class_names(prompt)]


def _qimage_to_pil(qimage: QImage):
    """Convert QImage to RGB PIL Image without PNG encode/decode."""
    from PIL import Image

    if qimage is None or qimage.isNull():
        return None

    image = qimage
    if image.format() != QImage.Format.Format_RGBA8888:
        image = image.convertToFormat(QImage.Format.Format_RGBA8888)

    width = image.width()
    height = image.height()
    bytes_per_line = image.bytesPerLine()
    ptr = image.constBits()
    # PySide6 returns memoryview / sip.array; copy into contiguous buffer
    buf = bytes(ptr) if not isinstance(ptr, (bytes, bytearray)) else ptr
    arr = np.frombuffer(buf, dtype=np.uint8).reshape((height, bytes_per_line))
    arr = arr[:, : width * 4].reshape((height, width, 4))
    rgb = arr[:, :, :3].copy()
    return Image.fromarray(rgb, mode="RGB")


class SingleAnnotationWorker(QThread):
    """后台线程执行单张图片自动标注（重构版，使用统一处理模块）"""

    progress = Signal(str)
    # Must NOT be named `finished` — that shadows QThread.finished used for lifecycle.
    annotation_finished = Signal(list)
    error = Signal(str)

    def __init__(
        self,

        grounding_model: Optional['GroundingDINOModel'] = None,
        sam_model: Optional['SAM3Model'] = None,
        image: Optional[QImage] = None,
        prompt: str = "",
        box_threshold: float = 0.25,
        text_threshold: float = 0.25,
        enable_segmentation: bool = False,
        class_names: List[str] = None,
        nms_threshold: float = 0.5,
        iou_threshold: float = 0.5,
        sam_alignment_iou_threshold: float | None = None,
        model: Optional['GroundingDINOModel'] = None,
        use_amp: bool = True,
        model_ctrl=None,
        project_class_names=None,
        unmatched: str = UNMATCHED_CREATE,
    ):
        super().__init__()
        if grounding_model is None:
            grounding_model = model
        self._grounding_model = grounding_model
        self._sam_model = sam_model
        self._image = image
        self._prompt = prompt
        self._box_threshold = box_threshold
        self._text_threshold = text_threshold
        self._enable_segmentation = enable_segmentation
        self._class_names = class_names or []
        self._nms_threshold = nms_threshold
        self._iou_threshold = iou_threshold
        self._sam_alignment_iou_threshold = sam_alignment_iou_threshold if sam_alignment_iou_threshold is not None else iou_threshold
        self._use_amp = use_amp
        self._model_ctrl = model_ctrl
        self._project_class_names = dict(project_class_names or {})
        self._unmatched = unmatched
        self._is_cancelled = False

    @property
    def _detector_model(self):
        handle = resolve_detector_handle(
            grounding=self._grounding_model,
            model_ctrl=self._model_ctrl,
        )
        if handle is None:
            raise RuntimeError("No detection model loaded: load a detector first")
        return handle


    def _is_valid_annotation(self, x_center: float, y_center: float, width: float, height: float, class_name: str) -> bool:
        if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 0 < width <= 1 and 0 < height <= 1):
            return False

        area = width * height
        if area > 0.90:
            return False
        if area < 0.0001:
            return False

        aspect_ratio = width / height if height > 0 else float("inf")
        if aspect_ratio > 10.0 or aspect_ratio < 0.1:
            return False

        if area >= 0.5:
            center_distance = abs(x_center - 0.5) + abs(y_center - 0.5)
            if center_distance > 0.4:
                return False

        return True

    def cancel(self):
        """请求取消任务（若检测器支持 request_cancel 则调用）"""
        self._is_cancelled = True
        try:
            det = self._detector_model
        except Exception:
            det = None
        if det is not None and hasattr(det, "request_cancel"):
            det.request_cancel()

    def run(self):
        """
        执行自动标注任务（重构版）
        
        使用统一的 process_raw_detections 处理模块处理检测结果
        """
        ctrl = self._model_ctrl
        if ctrl is None:
            self.error.emit(tr("dialog.auto.missing_ctrl"))
            return
        ctrl.acquire_inference_lease()
        try:
            if self._is_cancelled:
                return

            self.progress.emit(tr("dialog.auto.worker_prepare"))

            # Convert QImage to PIL Image without PNG round-trip
            from PIL import Image

            pil_image = _qimage_to_pil(self._image)
            if pil_image is None:
                raise RuntimeError("Failed to convert QImage to PIL Image")

            if self._is_cancelled:
                return

            # 获取图片尺寸
            img_width, img_height = pil_image.size
            self.progress.emit(tr("dialog.auto.worker_size", w=img_width, h=img_height))

            self.progress.emit(tr("dialog.auto.worker_infer"))
            result = self._detector_model.infer(
                image=pil_image,
                text_prompt=self._prompt,
                box_threshold=self._box_threshold,
                text_threshold=self._text_threshold,
                use_amp=self._use_amp,
            )

            if self._is_cancelled:
                return

            if result is None:
                self.progress.emit(tr("dialog.auto.worker_none_res"))
                self.annotation_finished.emit([])
                return

            if not result.boxes:
                self.progress.emit(tr("dialog.auto.worker_no_targets"))
                self.annotation_finished.emit([])
                return

            self.progress.emit(tr("dialog.auto.worker_returned", count=len(result.boxes)))

            # 使用统一的处理模块处理检测结果
            # process_raw_detections 内部完成：
            # 1. 坐标转换（像素→YOLO格式）
            # 2. 标签映射
            # 3. NMS过滤
            # 4. 质量验证
            final_annotations = _apply_class_policy(
                process_raw_detections(
                    boxes=result.boxes,
                    labels=result.labels,
                    scores=result.scores,
                    class_names=self._class_names,
                    img_width=img_width,
                    img_height=img_height,
                    nms_threshold=self._nms_threshold
                ),
                self._project_class_names,
                self._unmatched,
            )

            results = [
                AutoAnnotationResult(class_name=class_name, bbox=bbox, score=score)
                for class_name, bbox, score in final_annotations
            ]

            if self._enable_segmentation and self._sam_model is not None and self._sam_model.is_loaded():
                polygons = self._sam_model.align_detections(
                    pil_image,
                    self._prompt,
                    [item.bbox for item in results],
                    iou_threshold=self._sam_alignment_iou_threshold,
                )
                self._emit_sam_diagnostics(len(results))
                for item, polygon in zip(results, polygons):
                    item.polygon = polygon

            self.progress.emit(tr("dialog.auto.worker_done", count=len(results)))
            self.annotation_finished.emit(results)

        except Exception as e:
            import traceback
            error_detail = f"{str(e)}\n\n{traceback.format_exc()}"
            self.error.emit(error_detail)
        finally:
            ctrl.release_inference_lease()

    def _run_for_test(self):
        from PIL import Image

        if isinstance(self._image, QImage):
            pil_image = Image.new("RGB", (self._image.width(), self._image.height()))
            img_width, img_height = pil_image.size
        else:
            pil_image = self._image
            img_width, img_height = pil_image.size

        result = self._detector_model.infer(
            image=pil_image,
            text_prompt=self._prompt,
            box_threshold=self._box_threshold,
            text_threshold=self._text_threshold,
            use_amp=self._use_amp,
        )
        final_annotations = _apply_class_policy(
            process_raw_detections(
                boxes=result.boxes,
                labels=result.labels,
                scores=result.scores,
                class_names=self._class_names,
                img_width=img_width,
                img_height=img_height,
                nms_threshold=self._nms_threshold,
            ),
            self._project_class_names,
            self._unmatched,
        )
        results = [
            AutoAnnotationResult(class_name=class_name, bbox=bbox, score=score)
            for class_name, bbox, score in final_annotations
        ]
        if self._enable_segmentation and self._sam_model is not None and self._sam_model.is_loaded():
            polygons = self._sam_model.align_detections(
                pil_image,
                self._prompt,
                [item.bbox for item in results],
                iou_threshold=self._sam_alignment_iou_threshold,
            )
            for item, polygon in zip(results, polygons):
                item.polygon = polygon
        return results

    def _emit_sam_diagnostics(self, detection_count: int):
        if self._sam_model is None or not hasattr(self._sam_model, "get_last_alignment_info"):
            return
        info = self._sam_model.get_last_alignment_info()
        if not info:
            return

        self.progress.emit(
            tr(
                "dialog.auto.log_sam_diag",
                det=detection_count,
                sb=info.get("sam_box_count", 0),
                sm=info.get("sam_mask_count", 0),
                m=info.get("matched_count", 0),
                iou=info.get("alignment_iou_threshold", 0.0),
                mode=info.get("alignment_mode", "unknown"),
            )
        )
        if info.get("error"):
            self.progress.emit(tr("dialog.auto.log_sam_err", err=info["error"]))


# 包装批量结果以解决 PySide6 Signal(dict) 传递问题
class BatchResultsWrapper(QObject):
    def __init__(self, results: Dict[int, List]):
        super().__init__()
        self.results = results


class BatchAnnotationWorker(QThread):
    """
    批量标注多张图片（重构版）
    
    使用统一的 process_raw_detections 处理模块处理检测结果
    """

    progress = Signal(str)  # Status message
    batch_progress = Signal(int, int)  # current, total
    image_finished = Signal(int, list)  # frame_index, annotations
    batch_finished = Signal(object)  # BatchResultsWrapper
    error = Signal(str)

    def __init__(
        self,
        grounding_model: 'GroundingDINOModel',
        sam_model: Optional['SAM3Model'],
        image_files: List[Path],
        prompt: str,
        box_threshold: float,
        text_threshold: float,
        enable_segmentation: bool = False,
        class_names: List[str] = None,
        nms_threshold: float = 0.5,
        iou_threshold: float = 0.5,
        sam_alignment_iou_threshold: float | None = None,
        use_amp: bool = True,
        model_ctrl=None,
        project_class_names=None,
        unmatched: str = UNMATCHED_CREATE,
    ):
        super().__init__()
        self._grounding_model = grounding_model
        self._sam_model = sam_model
        self._enable_segmentation = enable_segmentation
        self._image_files = image_files
        self._prompt = prompt
        self._box_threshold = box_threshold
        self._text_threshold = text_threshold
        self._class_names = class_names or []
        self._nms_threshold = nms_threshold
        self._iou_threshold = iou_threshold
        self._sam_alignment_iou_threshold = sam_alignment_iou_threshold if sam_alignment_iou_threshold is not None else iou_threshold
        self._use_amp = use_amp
        self._model_ctrl = model_ctrl
        self._project_class_names = dict(project_class_names or {})
        self._unmatched = unmatched
        self._is_cancelled = False

    @property
    def _detector_model(self):
        handle = resolve_detector_handle(
            grounding=self._grounding_model,
            model_ctrl=self._model_ctrl,
        )
        if handle is None:
            raise RuntimeError("No detection model loaded: load a detector first")
        return handle


    def cancel(self):
        """请求取消任务（若检测器支持 request_cancel 则调用）"""
        self._is_cancelled = True
        try:
            det = self._detector_model
        except Exception:
            det = None
        if det is not None and hasattr(det, "request_cancel"):
            det.request_cancel()

    @staticmethod
    def _decode_image(img_path: Path):
        """Decode image path to RGB PIL; None on failure."""
        from PIL import Image

        img_path_str = str(img_path)
        try:
            img_array = np.fromfile(img_path_str, dtype=np.uint8)
            img_array = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            if img_array is None:
                img_array = cv2.imread(img_path_str)
        except Exception:
            img_array = cv2.imread(img_path_str)
        if img_array is None:
            return None
        img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
        return Image.fromarray(img_array).convert("RGB")

    def run(self):
        """批量标注：预读下一张与当前推理重叠（仍逐张串行 GPU 推理）。"""
        def _file_log(msg):
            return

        ctrl = self._model_ctrl
        if ctrl is None:
            self.error.emit(tr("dialog.auto.missing_ctrl"))
            return
        ctrl.acquire_inference_lease()
        try:
            from concurrent.futures import ThreadPoolExecutor

            total = len(self._image_files)
            results: Dict[int, List] = {}
            self.progress.emit(tr("dialog.auto.worker_batch_start", total=total))

            with ThreadPoolExecutor(max_workers=1) as io_pool:
                next_future = None
                if total > 0:
                    next_future = io_pool.submit(self._decode_image, self._image_files[0])

                for idx, img_path in enumerate(self._image_files):
                    if self._is_cancelled:
                        if next_future is not None:
                            next_future.cancel()
                        self.progress.emit(tr("dialog.auto.worker_batch_cancelled"))
                        return

                    self.batch_progress.emit(idx + 1, total)
                    self.progress.emit(tr("dialog.auto.worker_batch_item", idx=idx + 1, total=total, name=img_path.name))

                    prefetch = None
                    if idx + 1 < total and not self._is_cancelled:
                        prefetch = io_pool.submit(self._decode_image, self._image_files[idx + 1])

                    pil_image = None
                    if next_future is not None:
                        try:
                            pil_image = next_future.result()
                        except Exception:
                            pil_image = None
                    next_future = prefetch

                    if pil_image is None:
                        self.progress.emit(tr("dialog.auto.worker_skip_read", name=img_path.name))
                        continue

                    img_width, img_height = pil_image.size
                    _file_log(f"[{idx+1}/{total}] 调用 infer(), image={img_width}x{img_height}")
                    result = self._detector_model.infer(
                        image=pil_image,
                        text_prompt=self._prompt,
                        box_threshold=self._box_threshold,
                        text_threshold=self._text_threshold,
                        use_amp=self._use_amp,
                    )

                    if result is None:
                        self.progress.emit(tr("dialog.auto.worker_keep_old", name=img_path.name))
                        continue

                    if not result.boxes:
                        results[idx] = []
                        self.image_finished.emit(idx, [])
                        continue

                    final_annotations = _apply_class_policy(
                        process_raw_detections(
                            boxes=result.boxes,
                            labels=result.labels,
                            scores=result.scores,
                            class_names=self._class_names,
                            img_width=img_width,
                            img_height=img_height,
                            nms_threshold=self._nms_threshold
                        ),
                        self._project_class_names,
                        self._unmatched,
                    )
                    processed_results = [
                        AutoAnnotationResult(class_name=class_name, bbox=bbox, score=score)
                        for class_name, bbox, score in final_annotations
                    ]
                    if self._enable_segmentation and self._sam_model is not None and self._sam_model.is_loaded():
                        polygons = self._sam_model.align_detections(
                            pil_image,
                            self._prompt,
                            [item.bbox for item in processed_results],
                            iou_threshold=self._sam_alignment_iou_threshold,
                        )
                        for item, polygon in zip(processed_results, polygons):
                            item.polygon = polygon

                    results[idx] = processed_results
                    self.image_finished.emit(idx, processed_results)

            if self._is_cancelled:
                return

            self.batch_progress.emit(total, total)
            self.progress.emit(tr("dialog.auto.worker_batch_done", total=total))
            self.batch_finished.emit(BatchResultsWrapper(results))

        except Exception as e:
            import traceback
            self.error.emit(f"{str(e)}\n\n{traceback.format_exc()}")
        finally:
            ctrl.release_inference_lease()


class AutoAnnotateDialog(QDialog):
    """自动标注对话框 - 支持单张和批量模式"""

    def __init__(self, grounding_model: 'GroundingDINOModel', sam_model: Optional['SAM3Model'] = None, model_ctrl=None, parent=None, batch_mode: bool = False, image_files: Optional[List[Path]] = None, project_class_names=None):
        super().__init__(parent)
        self._model = grounding_model
        self._sam_model = sam_model
        self._model_ctrl = model_ctrl
        self._project_class_names = dict(project_class_names or {})
        self._batch_mode = batch_mode
        self._image_files = image_files or []
        self._annotations: List[AutoAnnotationResult] = []
        self._batch_results: Dict[int, List] = {}
        self._split_result: Dict[int, str] = {}  # frame_index -> "train"/"val"/"test"
        self._worker: Optional[QThread] = None
        self._close_when_worker_done = False
        self._accept_when_worker_done = False
        self._setup_ui()

        # Set mode
        if self._batch_mode and self._image_files:
            self._set_batch_mode()
        else:
            self._set_single_mode()

    def _setup_ui(self):
        """设置UI"""
        self.setWindowTitle(tr("dialog.auto.title"))
        apply_dialog_chrome(self, min_width=580)
        check_url = (
            Path(__file__).resolve().parents[1] / "resources" / "check_white.png"
        ).resolve().as_posix()
        self.setStyleSheet(
            self.styleSheet()
            + f"""
            QFrame#recessedParchment {{
                background-color: {BG_PARCHMENT};
                border: 1px solid {BORDER_HAIRLINE};
                border-radius: 8px;
            }}
            QFrame#recessedParchment QLabel {{
                background: transparent;
            }}
            QFrame#recessedLog {{
                background-color: {BG_LOG_RECESSED};
                border: 1px solid {BORDER_HAIRLINE};
                border-radius: 8px;
            }}
            QFrame#recessedLog QLabel {{
                background: transparent;
            }}
            QFrame#modeTrack {{
                background-color: {BG_PAPER_ACTIVE};
                border: 1px solid {BORDER_HAIRLINE};
                border-radius: 8px;
            }}
            QPushButton#segModeBtn {{
                background: transparent;
                border: 1px solid transparent;
                border-radius: 6px;
                padding: 5px 12px;
                color: {INK_SECONDARY};
                font-weight: 500;
            }}
            QPushButton#segModeBtn:hover {{
                color: {INK_PRIMARY};
            }}
            QPushButton#segModeBtn:checked {{
                background-color: {BG_CARD};
                border: 1px solid {ACCENT_CINNABAR};
                color: {ACCENT_CINNABAR};
                font-weight: 700;
            }}
            QPushButton#presetPillBtn {{
                background-color: {BG_PAPER};
                border: 1px solid {BORDER_HAIRLINE};
                border-radius: 5px;
                padding: 2px 9px;
                color: {INK_SECONDARY};
                font-size: 11.5px;
            }}
            QPushButton#presetPillBtn:hover {{
                border-color: {BORDER_STRONG};
                color: {INK_PRIMARY};
            }}
            QPushButton#presetPillBtn[active="true"] {{
                background-color: {ACCENT_CINNABAR_TINT};
                border: 1px solid {ACCENT_CINNABAR};
                color: {ACCENT_CINNABAR};
                font-weight: 700;
            }}
            QCheckBox::indicator {{
                width: 15px;
                height: 15px;
                border: 1.5px solid {BORDER_STRONG};
                border-radius: 4px;
                background-color: {BG_CARD};
            }}
            QCheckBox::indicator:hover {{
                border-color: {ACCENT_CINNABAR};
            }}
            QCheckBox::indicator:checked {{
                background-color: {ACCENT_CINNABAR};
                border-color: {ACCENT_CINNABAR};
                image: url({check_url});
            }}
            """
        )

        detector = resolve_detector_handle(
            grounding=self._model,
            model_ctrl=self._model_ctrl,
        )
        is_closed_set = detector is not None and hasattr(detector, "class_names_list")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(10)

        # ---- Header ----
        head_row = QHBoxLayout()
        head_row.setSpacing(10)
        title_lbl = QLabel(tr("dialog.auto.header"), self)
        title_lbl.setStyleSheet(
            f"color: {INK_PRIMARY}; font-size: 18px; font-weight: 700; background: transparent;"
        )
        head_row.addWidget(title_lbl)
        badge_text = tr("dialog.auto.engine_yolo") if is_closed_set else tr("dialog.auto.engine_gdino")
        engine_badge = make_pill_badge(badge_text, ACCENT_CINNABAR_TINT, ACCENT_CINNABAR, self)
        engine_badge.setStyleSheet(
            engine_badge.styleSheet() + " border: 1px solid #EBC5BF;"
        )
        head_row.addWidget(engine_badge)
        head_row.addStretch(1)
        layout.addLayout(head_row)

        sub_lbl = QLabel(tr("dialog.auto.subtitle"), self)
        sub_lbl.setStyleSheet(f"color: {INK_SECONDARY}; font-size: 12px; background: transparent;")
        layout.addWidget(sub_lbl)
        layout.addWidget(make_hairline(self))

        # ---- 01 Mode & Prompt (flat on warm paper) ----
        layout.addWidget(_make_section_heading("01", tr("dialog.auto.sec_01"), self))

        mode_track = QFrame(self)
        mode_track.setObjectName("modeTrack")
        track_layout = QHBoxLayout(mode_track)
        track_layout.setContentsMargins(3, 3, 3, 3)
        track_layout.setSpacing(4)

        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.single_mode_btn = QPushButton(tr("dialog.auto.single_mode"), mode_track)
        self.single_mode_btn.setObjectName("segModeBtn")
        self.single_mode_btn.setCheckable(True)
        self.single_mode_btn.setChecked(True)
        self.single_mode_btn.setCursor(Qt.PointingHandCursor)

        n_imgs = len(self._image_files)
        batch_text = (
            tr("dialog.auto.batch_mode_count", count=n_imgs)
            if n_imgs
            else tr("dialog.auto.batch_mode")
        )
        self.batch_mode_btn = QPushButton(batch_text, mode_track)
        self.batch_mode_btn.setObjectName("segModeBtn")
        self.batch_mode_btn.setCheckable(True)
        self.batch_mode_btn.setCursor(Qt.PointingHandCursor)

        self.mode_group.addButton(self.single_mode_btn, 0)
        self.mode_group.addButton(self.batch_mode_btn, 1)
        self.single_mode_btn.toggled.connect(self._on_mode_changed)
        track_layout.addWidget(self.single_mode_btn, stretch=1)
        track_layout.addWidget(self.batch_mode_btn, stretch=1)
        layout.addWidget(mode_track)

        prompt_lbl = QLabel(tr("dialog.auto.prompt_label"), self)
        prompt_lbl.setStyleSheet(
            f"color: {INK_SECONDARY}; font-size: 11.5px; font-weight: 600; background: transparent;"
        )
        layout.addWidget(prompt_lbl)

        self.prompt_input = QLineEdit(self)
        self.prompt_input.setPlaceholderText(tr("dialog.auto.prompt_placeholder"))
        self.prompt_input.setText("person, car, bicycle")
        self.prompt_input.setStyleSheet(
            f"background-color: {BG_CARD}; border: 1px solid {BORDER_STRONG}; "
            f"border-radius: 6px; padding: 6px 10px; color: {INK_PRIMARY};"
        )
        layout.addWidget(self.prompt_input)

        opts_row = QHBoxLayout()
        opts_row.setSpacing(10)
        unk_lbl = QLabel(tr("dialog.auto.unknown_label"), self)
        unk_lbl.setStyleSheet(f"color: {INK_SECONDARY}; font-size: 12px; background: transparent;")
        opts_row.addWidget(unk_lbl)

        self._unmatched_combo = QComboBox(self)
        self._unmatched_combo.addItem(tr("dialog.detect.unmatched_create"), UNMATCHED_CREATE)
        self._unmatched_combo.addItem(tr("dialog.detect.unmatched_skip"), UNMATCHED_SKIP)
        self._unmatched_combo.setStyleSheet(
            f"background-color: {BG_PARCHMENT}; border: 1px solid {BORDER_HAIRLINE}; "
            f"border-radius: 6px; padding: 4px 8px;"
        )
        opts_row.addWidget(self._unmatched_combo)
        opts_row.addSpacing(4)

        self.use_gpu = QCheckBox(tr("dialog.auto.gpu_amp"), self)
        self.use_gpu.setChecked(True)
        self.use_gpu.setToolTip(tr("dialog.auto.gpu_amp_tip"))
        opts_row.addWidget(self.use_gpu)

        self._segmentation_checkbox = QCheckBox(tr("dialog.auto.seg_checkbox"), self)
        self._segmentation_checkbox.setChecked(False)
        self._segmentation_checkbox.setEnabled(True)
        self._segmentation_checkbox.setToolTip(tr("dialog.auto.seg_tip"))
        opts_row.addWidget(self._segmentation_checkbox)

        self.prompt_enhance_check = QCheckBox(tr("dialog.auto.enhance_checkbox"), self)
        self.prompt_enhance_check.setChecked(False)
        self.prompt_enhance_check.setToolTip(tr("dialog.auto.enhance_tip"))
        opts_row.addWidget(self.prompt_enhance_check)
        opts_row.addStretch(1)
        layout.addLayout(opts_row)

        self._model_hint_label = make_notice_banner("", tone="amber", parent=self)
        if is_closed_set:
            self._model_hint_label.setText(tr("dialog.auto.yolo_hint"))
            self.prompt_input.setPlaceholderText(tr("dialog.auto.prompt_yolo_placeholder"))
        else:
            self._model_hint_label.setVisible(False)
        layout.addWidget(self._model_hint_label)

        # ---- 02 Threshold Parameters Grid (recessed parchment) ----
        thresh_panel = QFrame(self)
        thresh_panel.setObjectName("recessedParchment")
        tp_layout = QVBoxLayout(thresh_panel)
        tp_layout.setContentsMargins(12, 10, 12, 12)
        tp_layout.setSpacing(10)
        tp_layout.addWidget(_make_section_heading("02", tr("dialog.auto.sec_02"), thresh_panel))

        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(10)

        c_box, self.box_threshold = _make_threshold_cell(
            tr("dialog.auto.t_box"), tr("dialog.auto.t_box_hint"), 1, 100, 25, tr("dialog.auto.t_box_tip"), thresh_panel
        )
        c_txt, self.text_threshold = _make_threshold_cell(
            tr("dialog.auto.t_text"), tr("dialog.auto.t_text_hint"), 1, 100, 25, tr("dialog.auto.t_text_tip"), thresh_panel
        )
        c_nms, self.nms_threshold = _make_threshold_cell(
            tr("dialog.auto.t_nms"), tr("dialog.auto.t_nms_hint"), 10, 100, 50, tr("dialog.auto.t_nms_tip"), thresh_panel
        )
        c_iou, self.iou_threshold = _make_threshold_cell(
            tr("dialog.auto.t_iou"), tr("dialog.auto.t_iou_hint"), 10, 95, 50, tr("dialog.auto.t_iou_tip"), thresh_panel
        )
        c_salign, self.sam_alignment_iou_threshold = _make_threshold_cell(
            tr("dialog.auto.t_salign"), tr("dialog.auto.t_salign_hint"), 1, 95, 10, tr("dialog.auto.t_salign_tip"), thresh_panel
        )
        c_sconf, self.sam_confidence_threshold = _make_threshold_cell(
            tr("dialog.auto.t_sconf"), tr("dialog.auto.t_sconf_hint"), 1, 100, 25, tr("dialog.auto.t_sconf_tip"), thresh_panel
        )

        grid.addWidget(c_box, 0, 0)
        grid.addWidget(c_txt, 0, 1)
        grid.addWidget(c_nms, 1, 0)
        grid.addWidget(c_iou, 1, 1)
        grid.addWidget(c_salign, 2, 0)
        grid.addWidget(c_sconf, 2, 1)
        tp_layout.addLayout(grid)
        layout.addWidget(thresh_panel)

        # ---- 03 Dataset Split (recessed parchment) ----
        split_panel = QFrame(self)
        split_panel.setObjectName("recessedParchment")
        sp_layout = QVBoxLayout(split_panel)
        sp_layout.setContentsMargins(12, 10, 12, 10)
        sp_layout.setSpacing(8)

        sp_head = QHBoxLayout()
        sp_head.setSpacing(8)
        self.split_group = ToggleSwitch(split_panel)
        self.split_group.setChecked(True)
        sp_head.addWidget(self.split_group)

        sp_title = QLabel(tr("dialog.auto.sec_03"), split_panel)
        sp_title.setStyleSheet(f"color: {INK_PRIMARY}; font-size: 12.5px; font-weight: 700;")
        sp_head.addWidget(sp_title)
        sp_head.addStretch(1)

        self.split_sum_label = make_pill_badge("= 100% ✓", ACCENT_JADE_TINT, ACCENT_JADE, split_panel)
        self.split_sum_label.setStyleSheet(
            self.split_sum_label.styleSheet()
            + f" font-family: {FONT_MONO}; border: 1px solid #BDD7C8;"
        )
        sp_head.addWidget(self.split_sum_label)
        sp_layout.addLayout(sp_head)

        self._split_body = QWidget(split_panel)
        self._split_body.setStyleSheet("background: transparent;")
        sb_layout = QVBoxLayout(self._split_body)
        sb_layout.setContentsMargins(0, 0, 0, 0)
        sb_layout.setSpacing(8)

        self._split_bar = _SplitRatioBar(self._split_body)
        sb_layout.addWidget(self._split_bar)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        preset_lbl = QLabel(tr("dialog.auto.presets_label"), self._split_body)
        preset_lbl.setStyleSheet(f"color: {INK_SECONDARY}; font-size: 12px;")
        preset_row.addWidget(preset_lbl)

        self._preset_buttons: list[tuple[QPushButton, tuple[int, int, int]]] = []
        for label, vals in [
            ("8:1:1", (80, 10, 10)),
            ("8:2:0", (80, 20, 0)),
            ("7:2:1", (70, 20, 10)),
            (tr("dialog.auto.all_train"), (100, 0, 0)),
        ]:
            btn = QPushButton(label, self._split_body)
            btn.setObjectName("presetPillBtn")
            btn.setFixedHeight(24)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _=False, v=vals: self._apply_split_preset(*v))
            preset_row.addWidget(btn)
            self._preset_buttons.append((btn, vals))
        preset_row.addStretch(1)
        sb_layout.addLayout(preset_row)

        ratio_row = QHBoxLayout()
        ratio_row.setSpacing(8)
        for dot_color, name, attr, default_v in (
            (ACCENT_JADE, "Train", "split_train", 80),
            (ACCENT_CINNABAR, "Val", "split_val", 10),
            (BADGE_TEST, "Test", "split_test", 10),
        ):
            dot = QLabel("●", self._split_body)
            dot.setStyleSheet(f"color: {dot_color}; font-size: 10px;")
            lbl = QLabel(name, self._split_body)
            lbl.setStyleSheet(f"color: {INK_PRIMARY}; font-size: 12px; font-weight: 600;")
            spin = QSpinBox(self._split_body)
            spin.setRange(0, 100)
            spin.setValue(default_v)
            spin.setSuffix("%")
            spin.setFixedWidth(64)
            spin.setStyleSheet(
                f"background-color: {BG_PAPER}; border: 1px solid {BORDER_HAIRLINE}; "
                f"border-radius: 5px; padding: 2px 4px; font-family: {FONT_MONO};"
            )
            spin.valueChanged.connect(self._on_split_changed)
            setattr(self, attr, spin)
            ratio_row.addWidget(dot)
            ratio_row.addWidget(lbl)
            ratio_row.addWidget(spin)

        ratio_row.addStretch(1)
        self.split_fixed_seed = QCheckBox(tr("dialog.auto.fixed_seed"), self._split_body)
        self.split_fixed_seed.setChecked(True)
        ratio_row.addWidget(self.split_fixed_seed)
        sb_layout.addLayout(ratio_row)

        sp_layout.addWidget(self._split_body)
        self.split_group.toggled.connect(self._split_body.setEnabled)
        layout.addWidget(split_panel)

        self._prompt_enhancer = PromptEnhancer(enable_remote_sensing=True)

        # ---- 04 Log Box (recessed darker parchment) ----
        log_panel = QFrame(self)
        log_panel.setObjectName("recessedLog")
        log_layout = QVBoxLayout(log_panel)
        log_layout.setContentsMargins(12, 8, 12, 8)
        log_layout.setSpacing(6)

        log_top = QHBoxLayout()
        log_hdr = QLabel(tr("dialog.auto.sec_04"), log_panel)
        log_hdr.setStyleSheet(f"color: {INK_SECONDARY}; font-size: 11.5px; font-weight: 600;")
        log_top.addWidget(log_hdr)
        log_top.addStretch(1)
        self.progress_label = QLabel("", log_panel)
        self.progress_label.setStyleSheet(f"color: {ACCENT_CINNABAR}; font-size: 11.5px; font-weight: 600;")
        log_top.addWidget(self.progress_label)
        log_layout.addLayout(log_top)

        progress_row = QHBoxLayout()
        progress_row.setContentsMargins(0, 2, 0, 2)
        progress_row.setSpacing(8)
        self.progress_bar = QProgressBar(log_panel)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(8)
        self.progress_bar.hide()
        self.progress_pct_label = QLabel("", log_panel)
        self.progress_pct_label.setStyleSheet(
            f"color: {ACCENT_CINNABAR}; font-family: {FONT_MONO}; "
            f"font-size: 11px; font-weight: 700; background: transparent;"
        )
        self.progress_pct_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.progress_pct_label.setMinimumWidth(36)
        self.progress_pct_label.hide()
        progress_row.addWidget(self.progress_bar, stretch=1)
        progress_row.addWidget(self.progress_pct_label)
        log_layout.addLayout(progress_row)

        self.log_text = QTextEdit(log_panel)
        self.log_text.setMaximumHeight(68)
        self.log_text.setReadOnly(True)
        self.log_text.setStyleSheet(
            f"background: transparent; border: none; color: {INK_SECONDARY}; "
            f"font-family: {FONT_MONO}; font-size: 11px; padding: 0;"
        )
        engine_name = tr("topbar.model_custom_yolo") if is_closed_set else tr("topbar.model_grounding_dino")
        self.log_text.setPlainText(tr("dialog.auto.log_ready", engine=engine_name))
        log_layout.addWidget(self.log_text)
        layout.addWidget(log_panel)

        layout.addWidget(make_hairline(self))

        # ---- Footer ----
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(8)
        footer_dot = QLabel("●", self)
        footer_dot.setStyleSheet(f"color: {ACCENT_CINNABAR}; font-size: 10px; background: transparent;")
        btn_layout.addWidget(footer_dot)

        self.batch_info_label = QLabel(tr("dialog.auto.footer_single"), self)
        self.batch_info_label.setStyleSheet(
            f"color: {INK_SECONDARY}; font-size: 12px; font-weight: 600; background: transparent;"
        )
        btn_layout.addWidget(self.batch_info_label)
        btn_layout.addStretch(1)

        self.cancel_btn = QPushButton(tr("common.cancel"), self)
        set_button_role(self.cancel_btn, "secondary")
        self.cancel_btn.clicked.connect(self._on_cancel)
        self.run_btn = QPushButton(tr("dialog.auto.run_btn"), self)
        set_button_role(self.run_btn, "primary")
        self.run_btn.clicked.connect(self._on_run)
        btn_layout.addWidget(self.cancel_btn)
        btn_layout.addWidget(self.run_btn)
        layout.addLayout(btn_layout)

        self._on_split_changed()

    def _set_single_mode(self):
        """设置单张模式"""
        self._batch_mode = False
        self.batch_info_label.setText(tr("dialog.auto.footer_single"))
        self.progress_bar.setRange(0, 0)
        self.split_group.setChecked(False)
        self.split_group.setEnabled(False)
        self._split_body.setEnabled(False)

    def _set_batch_mode(self):
        """设置批量模式"""
        self._batch_mode = True
        count = len(self._image_files)
        self.batch_info_label.setText(tr("dialog.auto.footer_batch", count=count))
        self.batch_mode_btn.setChecked(True)
        self.progress_bar.setRange(0, count)
        self.split_group.setEnabled(True)
        self.split_group.setChecked(True)
        self._split_body.setEnabled(True)

    # ── Split helpers ─────────────────────────────────────────────────────────

    def _apply_split_preset(self, train: int, val: int, test: int):
        """应用预设比例"""
        self.split_train.blockSignals(True)
        self.split_val.blockSignals(True)
        self.split_test.blockSignals(True)
        self.split_train.setValue(train)
        self.split_val.setValue(val)
        self.split_test.setValue(test)
        self.split_train.blockSignals(False)
        self.split_val.blockSignals(False)
        self.split_test.blockSignals(False)
        self._on_split_changed()

    def _on_split_changed(self):
        """划分比例变化时更新合计提示与比例条"""
        tr = self.split_train.value()
        va = self.split_val.value()
        te = self.split_test.value()
        self._split_bar.set_ratios(tr, va, te)

        for btn, vals in getattr(self, "_preset_buttons", []):
            is_match = (tr, va, te) == vals
            btn.setProperty("active", "true" if is_match else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        total = tr + va + te
        if total == 100:
            self.split_sum_label.setText("= 100% ✓")
            self.split_sum_label.setStyleSheet(
                f"background-color: {ACCENT_JADE_TINT}; color: {ACCENT_JADE}; "
                f"border: 1px solid #BDD7C8; border-radius: 5px; padding: 2px 8px; "
                f"font-family: {FONT_MONO}; font-size: 11px; font-weight: 700;"
            )
        else:
            self.split_sum_label.setText(f"= {total}% ✗")
            self.split_sum_label.setStyleSheet(
                f"background-color: {ACCENT_CINNABAR_TINT}; color: {ACCENT_CINNABAR}; "
                f"border: 1px solid #EBC5BF; border-radius: 5px; padding: 2px 8px; "
                f"font-family: {FONT_MONO}; font-size: 11px; font-weight: 700;"
            )

    def _compute_split(self, image_files: List[Path]) -> Dict[int, str]:
        """计算 train/val/test 划分，返回 {index: split_name}"""
        n = len(image_files)
        if n == 0:
            return {}

        train_pct = self.split_train.value() / 100.0
        val_pct   = self.split_val.value()   / 100.0
        test_pct  = self.split_test.value()  / 100.0

        indices = list(range(n))
        seed = 42 if self.split_fixed_seed.isChecked() else None
        rng = random.Random(seed)
        rng.shuffle(indices)

        n_train, n_val, _n_test = allocate_split_counts(n, train_pct, val_pct, test_pct)
        train_end = n_train
        val_end   = n_train + n_val

        result: Dict[int, str] = {}
        for pos, idx in enumerate(indices):
            if pos < train_end:
                result[idx] = "train"
            elif pos < val_end:
                result[idx] = "val"
            else:
                result[idx] = "test"
        return result

    # ─────────────────────────────────────────────────────────────────────────

    def _on_mode_changed(self):
        """模式切换"""
        if self.batch_mode_btn.isChecked():
            if self._image_files:
                self._set_batch_mode()
            else:
                QMessageBox.warning(self, tr("common.warning"), tr("dialog.auto.no_images_warn"))
                self.single_mode_btn.setChecked(True)
        else:
            self._set_single_mode()

    def _log(self, message: str) -> None:
        """添加日志"""
        self.log_text.append(message)

    def _apply_sam_settings(self) -> None:
        if self._sam_model is None or not self._sam_model.is_loaded():
            return
        if hasattr(self._sam_model, "set_confidence_threshold"):
            self._sam_model.set_confidence_threshold(self.sam_confidence_threshold.value() / 100.0)

    def _on_run(self) -> None:
        """运行自动标注"""
        if self._model_ctrl is None:
            QMessageBox.warning(
                self,
                tr("common.warning"),
                tr("dialog.auto.missing_ctrl"),
            )
            return

        detector = resolve_detector_handle(
            grounding=self._model,
            model_ctrl=self._model_ctrl,
        )
        if detector is None:
            QMessageBox.warning(self, tr("common.warning"), tr("dialog.auto.load_detector_warn"))
            return

        prompt = self.prompt_input.text().strip()
        closed_set = hasattr(detector, "class_names_list")
        if not closed_set and not prompt:
            QMessageBox.warning(self, tr("common.warning"), tr("dialog.auto.prompt_warn"))
            return

        # Clear stale cancel from a previous Cancel click
        if hasattr(detector, "clear_cancel"):
            detector.clear_cancel()

        # Disable controls
        self.run_btn.setEnabled(False)
        self.prompt_input.setEnabled(False)
        self.single_mode_btn.setEnabled(False)
        self.batch_mode_btn.setEnabled(False)
        if self._batch_mode and self._image_files:
            self.progress_bar.setRange(0, len(self._image_files))
            self.progress_bar.setValue(0)
            self.progress_pct_label.setText("0%")
            self.progress_pct_label.show()
        else:
            self.progress_bar.setRange(0, 0)
            self.progress_pct_label.hide()
        self.progress_bar.show()
        self._log(tr("dialog.auto.log_prompt", val=prompt))
        self._log(tr("dialog.auto.log_box", val=self.box_threshold.value()))
        self._log(tr("dialog.auto.log_text", val=self.text_threshold.value()))
        self._log(tr("dialog.auto.log_nms", val=self.nms_threshold.value()))
        self._log(tr("dialog.auto.log_iou", val=self.iou_threshold.value()))
        self._log(tr("dialog.auto.log_salign", val=self.sam_alignment_iou_threshold.value()))
        self._log(tr("dialog.auto.log_sconf", val=self.sam_confidence_threshold.value()))

        box_thresh = self.box_threshold.value() / 100.0
        text_thresh = self.text_threshold.value() / 100.0
        # Both NMS and IOU controls describe NMS IoU; apply the stricter value
        nms_thresh = min(self.nms_threshold.value(), self.iou_threshold.value()) / 100.0
        iou_thresh = self.iou_threshold.value() / 100.0
        sam_align_iou_thresh = self.sam_alignment_iou_threshold.value() / 100.0
        use_amp = self.use_gpu.isChecked()
        self._apply_sam_settings()

        # 解析类别名称列表（与 infer() 一致：逗号/分号分隔，保留多词类名）
        if closed_set:
            class_names = list(detector.class_names_list())
            self._log(tr("dialog.auto.log_yolo_classes", classes=class_names))
        else:
            class_names = _class_names_from_prompt(prompt)
            self._log(tr("dialog.auto.log_classes", classes=class_names))
        self._log(
            tr(
                "dialog.auto.log_amp",
                state=tr("dialog.auto.log_amp_on") if use_amp else tr("dialog.auto.log_amp_off"),
            )
        )

        # 应用提示词增强（封闭集 YOLO 不改 names）
        if not closed_set and self.prompt_enhance_check.isChecked():
            original_prompt = prompt
            prompt = self._prompt_enhancer.enhance(prompt)
            class_names = self._prompt_enhancer.enhance_list(original_prompt)
            self._log(tr("dialog.auto.log_enhanced_prompt", val=prompt))
            self._log(tr("dialog.auto.log_enhanced_classes", classes=class_names))

        want_seg = self.is_segmentation_enabled()
        if want_seg:
            if self._model_ctrl is None:
                QMessageBox.warning(
                    self,
                    tr("common.warning"),
                    tr("dialog.auto.sam_no_ctrl"),
                )
                self._restore_controls()
                return
            if not self._model_ctrl.ensure_sam3_loaded(self):
                QMessageBox.warning(
                    self,
                    tr("dialog.auto.sam_aborted_title"),
                    tr("dialog.auto.sam_aborted_body"),
                )
                self._restore_controls()
                return
            # Refresh SAM handle after on-demand load
            self._sam_model = self._model_ctrl.get_sam_model()
            self._apply_sam_settings()

        if self._batch_mode and self._image_files:
            # Batch mode
            self._worker = BatchAnnotationWorker(
                self._model,
                self._sam_model,
                self._image_files,
                prompt,
                box_thresh,
                text_thresh,
                want_seg,
                class_names,
                nms_thresh,
                iou_thresh,
                sam_align_iou_thresh,
                use_amp=use_amp,
                model_ctrl=self._model_ctrl,
                project_class_names=self._project_class_names,
                unmatched=self.get_unmatched_policy(),
            )
            self._worker.batch_progress.connect(self._on_batch_progress)
            self._worker.batch_finished.connect(self._on_batch_finished)
        else:
            # Single image mode
            parent = self.parent()
            if parent and hasattr(parent, 'canvas') and parent.canvas._image:
                image = parent.canvas._image
            else:
                QMessageBox.warning(self, tr("common.warning"), tr("msg.no_image_loaded"))
                self._restore_controls()
                return

            self._worker = SingleAnnotationWorker(
                self._model,
                self._sam_model,
                image,
                prompt,
                box_thresh,
                text_thresh,
                want_seg,
                class_names,
                nms_thresh,
                iou_thresh,
                sam_align_iou_thresh,
                use_amp=use_amp,
                model_ctrl=self._model_ctrl,
                project_class_names=self._project_class_names,
                unmatched=self.get_unmatched_policy(),
            )
            self._worker.annotation_finished.connect(self._on_single_finished)

        self._worker.progress.connect(self._on_progress)
        self._worker.error.connect(self._on_error)
        # Inherited QThread.finished (not custom result signal) for deferred close.
        self._worker.finished.connect(self._on_worker_thread_finished)
        self._worker.start()

    def _restore_controls(self):
        """恢复控件状态"""
        self.run_btn.setEnabled(True)
        self.prompt_input.setEnabled(True)
        self.single_mode_btn.setEnabled(True)
        self.batch_mode_btn.setEnabled(True)
        self.progress_bar.hide()
        self.progress_pct_label.hide()

    def _on_cancel(self) -> None:
        """取消操作：协作打断 generate，线程结束后再关闭对话框。"""
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self.progress_label.setText(tr("common.stopping"))
            self.run_btn.setEnabled(False)
            self.cancel_btn.setEnabled(False)
            self._close_when_worker_done = True
            return
        self.reject()

    def _on_worker_thread_finished(self) -> None:
        """Worker thread fully stopped — finish deferred close/accept if requested."""
        if self._close_when_worker_done:
            self._close_when_worker_done = False
            self._accept_when_worker_done = False
            self.reject()
            return
        if self._accept_when_worker_done:
            self._accept_when_worker_done = False
            self.accept()

    def _on_progress(self, message: str) -> None:
        """进度更新"""
        self.progress_label.setText(message)
        self._log(message)

    def _on_batch_progress(self, current: int, total: int) -> None:
        """批量进度更新"""
        safe_total = max(1, int(total))
        self.progress_bar.setRange(0, safe_total)
        self.progress_bar.setValue(min(int(current), safe_total))
        pct = int(round(100 * current / total)) if total > 0 else 0
        self.progress_pct_label.setText(f"{pct}%")
        self.progress_pct_label.setVisible(True)
        self.progress_label.setText(tr("dialog.auto.progress_batch", current=current, total=total))

    def _defer_accept_until_worker_finished(self) -> None:
        """Accept only after QThread.finished — never timed wait(3000)."""
        if self._worker and self._worker.isRunning():
            self._accept_when_worker_done = True
            return
        self.accept()

    def _disconnect_worker_result_signals(self) -> None:
        """Disconnect result/progress/error; keep QThread.finished for deferred accept."""
        if not self._worker:
            return
        for signal_name in (
            "annotation_finished",
            "batch_finished",
            "progress",
            "batch_progress",
            "error",
        ):
            signal = getattr(self._worker, signal_name, None)
            if signal is None:
                continue
            try:
                signal.disconnect()
            except (RuntimeError, TypeError):
                pass

    def _on_single_finished(self, annotations: list) -> None:
        """单张模式完成"""
        if self._close_when_worker_done:
            return
        self._annotations = annotations
        self._log(tr("dialog.auto.log_found_single", count=len(annotations)))

        self._restore_controls()
        self.progress_label.setText(tr("dialog.auto.single_done_label", count=len(annotations)))
        self._disconnect_worker_result_signals()

        QMessageBox.information(
            self,
            tr("common.success"),
            tr("dialog.auto.single_done_msg", count=len(annotations)),
        )
        self._defer_accept_until_worker_finished()

    def _on_batch_finished(self, wrapper: object) -> None:
        """批量模式完成"""
        if self._close_when_worker_done:
            return
        self._log(f"[Debug] _on_batch_finished called")
        
        # 从 wrapper 中提取结果
        if isinstance(wrapper, BatchResultsWrapper):
            results = wrapper.results
        elif isinstance(wrapper, dict):
            results = wrapper
        else:
            logger.error(f"Unexpected batch result type: {type(wrapper)}")
            results = {}
        self._log(f"[Debug] extracted results with {len(results)} entries")
        
        self._batch_results = results
        total_count = sum(len(anns) for anns in results.values())
        self._log(tr("dialog.auto.log_found_batch", count=total_count))

        # ── 计算数据集划分 ──────────────────────────────────────────────────
        if self.split_group.isChecked() and self.split_group.isEnabled() and self._image_files:
            total_split = self.split_train.value() + self.split_val.value() + self.split_test.value()
            if total_split == 100:
                self._split_result = self._compute_split(self._image_files)
                counts = {"train": 0, "val": 0, "test": 0}
                for s in self._split_result.values():
                    counts[s] = counts.get(s, 0) + 1
                self._log(
                    tr(
                        "dialog.auto.log_split",
                        train=counts["train"],
                        val=counts["val"],
                        test=counts["test"],
                    )
                )
            else:
                self._log(tr("dialog.auto.log_split_skip", total=total_split))
                self._split_result = {}
        else:
            self._split_result = {}
        # ───────────────────────────────────────────────────────────────────

        self._restore_controls()
        self.progress_label.setText(tr("dialog.auto.batch_done_label", count=total_count))
        self._disconnect_worker_result_signals()

        split_info = ""
        if self._split_result:
            counts = {"train": 0, "val": 0, "test": 0}
            for s in self._split_result.values():
                counts[s] = counts.get(s, 0) + 1
            split_info = tr(
                "dialog.auto.batch_done_split",
                train=counts["train"],
                val=counts["val"],
                test=counts["test"],
            )

        QMessageBox.information(
            self,
            tr("common.done"),
            tr(
                "dialog.auto.batch_done_msg",
                frames=len(results),
                total=total_count,
                split=split_info,
            ),
        )
        self._defer_accept_until_worker_finished()

    def _on_error(self, error_msg: str) -> None:
        """错误"""
        if self._close_when_worker_done:
            return
        self._log(f"Error: {error_msg}")
        self._restore_controls()
        self.progress_label.setText(tr("dialog.auto.error_label"))

        display_error = error_msg if len(error_msg) < 500 else error_msg[:500] + "..."
        QMessageBox.critical(
            self, tr("common.error"), tr("dialog.auto.error_body", err=display_error)
        )

    def closeEvent(self, event):
        """对话框关闭时：线程未结束则忽略关闭，待 finished 后再关。"""
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self.progress_label.setText(tr("common.stopping"))
            self.run_btn.setEnabled(False)
            self.cancel_btn.setEnabled(False)
            self._close_when_worker_done = True
            event.ignore()
            return
        event.accept()

    def get_annotations(self) -> List[AutoAnnotationResult]:
        """获取单张模式标注结果"""
        return self._annotations

    def get_batch_results(self) -> Dict[int, List[AutoAnnotationResult]]:
        """获取批量模式标注结果"""
        return self._batch_results

    def get_split_result(self) -> Dict[int, str]:
        """获取数据集划分结果 {frame_index: 'train'/'val'/'test'}"""
        return self._split_result

    def is_batch_mode(self) -> bool:
        """是否为批量模式"""
        return self._batch_mode

    def get_prompt(self) -> str:
        """获取文本提示"""
        return self.prompt_input.text()

    def get_unmatched_policy(self) -> str:
        data = self._unmatched_combo.currentData()
        return data if data in (UNMATCHED_CREATE, UNMATCHED_SKIP) else UNMATCHED_CREATE

    def get_box_threshold(self) -> float:
        """获取框阈值"""
        return self.box_threshold.value() / 100.0

    def get_text_threshold(self) -> float:
        """获取文本阈值"""
        return self.text_threshold.value() / 100.0

    def get_nms_threshold(self) -> float:
        """获取NMS阈值"""
        return self.nms_threshold.value() / 100.0

    def get_iou_threshold(self) -> float:
        """获取IoU阈值"""
        return self.iou_threshold.value() / 100.0

    def is_segmentation_enabled(self):
        return self._segmentation_checkbox.isChecked()
