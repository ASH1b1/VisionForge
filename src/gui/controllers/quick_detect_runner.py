"""Background single-frame detection (+ optional SAM3 polygon refinement) runner."""
from __future__ import annotations

from typing import List, Optional

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from ..i18n import tr
from ..dialogs.auto_annotate_dialog import _qimage_to_pil
from ..dialogs.refine_segmentation_dialog import _prompt_from_class_names
from ..models.auto_annotation_result import AutoAnnotationResult
from ..models.detector_protocol import UNMATCHED_CREATE
from .detect_controller import detections_from_raw


class QuickDetectWorker(QThread):
    """Run single-frame detection for the canvas FloatingAiBar."""

    progress = Signal(str)
    finished_ok = Signal(list, int)  # results, expected_frame
    failed = Signal(str)

    def __init__(
        self,
        *,
        image: QImage,
        frame_index: int,
        prompt: str,
        box_threshold: float,
        text_threshold: float,
        nms_threshold: float,
        detector_model,
        model_ctrl,
        use_sam3: bool = False,
        sam_model=None,
        project_class_names: Optional[dict] = None,
        parent=None,
    ):
        super().__init__(parent)
        self._image = image
        self._frame_index = int(frame_index)
        self._prompt = prompt
        self._box_threshold = float(box_threshold)
        self._text_threshold = float(text_threshold)
        self._nms_threshold = float(nms_threshold)
        self._detector_model = detector_model
        self._model_ctrl = model_ctrl
        self._use_sam3 = bool(use_sam3)
        self._sam_model = sam_model
        self._project_class_names = dict(project_class_names or {})

    def run(self) -> None:
        ctrl = self._model_ctrl
        if ctrl is None:
            self.failed.emit(tr("model.missing_controller"))
            return
        if self._detector_model is None or not self._detector_model.is_loaded():
            self.failed.emit(tr("model.detector_not_loaded"))
            return

        ctrl.acquire_inference_lease()
        try:
            self.progress.emit(tr("model.quick_running"))
            pil_image = _qimage_to_pil(self._image)
            if pil_image is None:
                self.failed.emit(tr("model.quick_read_failed"))
                return

            result = self._detector_model.infer(
                image=pil_image,
                text_prompt=self._prompt,
                box_threshold=self._box_threshold,
                text_threshold=self._text_threshold,
            )
            if result is None:
                self.failed.emit(tr("model.quick_empty_result"))
                return
            if not result.boxes:
                self.finished_ok.emit([], self._frame_index)
                return

            class_names = None
            getter = getattr(self._detector_model, "class_names_list", None)
            if callable(getter):
                class_names = list(getter())

            detections: List[AutoAnnotationResult] = detections_from_raw(
                boxes=result.boxes,
                labels=result.labels,
                scores=result.scores,
                prompt=self._prompt,
                img_width=self._image.width(),
                img_height=self._image.height(),
                nms_threshold=self._nms_threshold,
                class_names=class_names,
                project_class_names=self._project_class_names,
                unmatched=UNMATCHED_CREATE,
            )

            if (
                self._use_sam3
                and detections
                and self._sam_model is not None
                and self._sam_model.is_loaded()
            ):
                self.progress.emit(tr("model.quick_sam_refining", count=len(detections)))
                bboxes = [d.bbox for d in detections]
                sam_prompt = self._prompt.strip() or _prompt_from_class_names(
                    self._project_class_names, []
                )
                polygons = self._sam_model.align_detections(
                    pil_image,
                    sam_prompt,
                    bboxes,
                    iou_threshold=0.1,
                )
                refined: List[AutoAnnotationResult] = []
                for det, poly in zip(detections, polygons):
                    refined.append(
                        AutoAnnotationResult(
                            class_name=det.class_name,
                            bbox=det.bbox,
                            score=det.score,
                            polygon=poly if poly and len(poly) >= 3 else det.polygon,
                        )
                    )
                detections = refined

            self.finished_ok.emit(detections, self._frame_index)
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            ctrl.release_inference_lease()
