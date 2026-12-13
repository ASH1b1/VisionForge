# src/gui/dialogs/__init__.py
from .about_dialog import AboutDialog
from .auto_annotate_dialog import AutoAnnotateDialog
from .detect_dialog import DetectDialog
from .image_resize_dialog import ImageResizeDialog
from .image_split_dialog import ImageSplitDialog
from .model_status_dialog import ModelStatusDialog
from .process_video_dialog import ProcessVideoDialog
from .refine_segmentation_dialog import RefineSegmentationDialog
from .replace_class_dialog import ReplaceClassDialog
from .shortcuts_dialog import ShortcutsDialog
from .split_config_dialog import SplitConfigDialog

__all__ = [
    "AboutDialog",
    "AutoAnnotateDialog",
    "DetectDialog",
    "ImageResizeDialog",
    "ImageSplitDialog",
    "ModelStatusDialog",
    "ProcessVideoDialog",
    "RefineSegmentationDialog",
    "ReplaceClassDialog",
    "ShortcutsDialog",
    "SplitConfigDialog",
]
