import json
import multiprocessing
import os
import sys
import traceback
from pathlib import Path

# PyInstaller --windowed (console=False) 模式下 sys.stdout / sys.stderr 为 None，
# transformers 依赖的 tqdm 在导入时调用 sys.stderr.isatty()，None 上会报 AttributeError。
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")


def _get_project_root() -> Path:
    """获取项目根目录，兼容 PyInstaller 打包（sys._MEIPASS）和源码运行（__file__）。"""
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


project_root = _get_project_root()
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

_sam3_src_dir = project_root / "sam3_src"
if _sam3_src_dir.exists() and str(_sam3_src_dir) not in sys.path:
    sys.path.insert(0, str(_sam3_src_dir))

from src.runtime_env import (
    bootstrap_runtime_env,
    is_openmp_duplicate_error,
    openmp_user_message,
)
from src.runtime_paths import (
    get_app_dir,
    get_bundle_root,
    is_frozen,
    resolve_bundled_path,
    resolve_model_subpath,
)

bootstrap_runtime_env()


def _parse_self_test_args(argv: list[str]) -> tuple[str | None, bool]:
    out_path: str | None = None
    test_models = "--self-test-models" in argv
    if "--self-test-out" in argv:
        idx = argv.index("--self-test-out")
        if idx + 1 < len(argv):
            out_path = argv[idx + 1]
    return out_path, test_models


def _set_windows_app_id():
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("VisionForge.Desktop.App")
        except Exception:
            pass


def _run_self_test(out_path: str, test_models: bool) -> int:
    """Run headless verification inside packaged or source runtime and emit JSON."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    report: dict = {"ok": False}
    try:
        import importlib
        import threading
        from PIL import Image as PILImage
        from PySide6.QtGui import QIcon
        from PySide6.QtWidgets import QApplication

        from src.product_config import get_product_config
        from src.gui.i18n import load_saved_language
        from src.gui.controllers.model_controller import ModelController
        from src.gui.dialogs.about_dialog import AboutDialog
        from src.gui.main_window import MainWindow
        from src.gui.models.grounding_dino_model import (
            GroundingDINOModel,
            _resolve_grounding_paths,
        )
        from src.gui.models.sam3_model import SAM3Model

        cfg = get_product_config()
        app = QApplication([sys.argv[0]])
        app.setApplicationName(cfg.app_name)
        app.setApplicationVersion(cfg.app_version)
        app.setOrganizationName(cfg.organization)
        load_saved_language()

        icon_path = None
        for relpath in (cfg.icon_relpath, cfg.app_icon_relpath, cfg.logo_filename):
            candidate = resolve_bundled_path(relpath)
            if candidate.exists():
                app.setWindowIcon(QIcon(str(candidate)))
                icon_path = str(candidate)
                break

        orig_load_gdino = ModelController.load_grounding_dino
        ModelController.load_grounding_dino = lambda self, root="": False
        try:
            window = MainWindow()
            about = AboutDialog(window)
            stylesheet_loaded = bool(window.styleSheet().strip())
            window_icon_loaded = not app.windowIcon().isNull()
            about_logo_loaded = about._load_logo() is not None
            about_qr_loaded = about._load_wechat_qr() is not None
            about.close()
            window.project.is_modified = False
            window.close()
        finally:
            ModelController.load_grounding_dino = orig_load_gdino

        import torch
        import transformers
        import onnxruntime

        sam3_root = resolve_bundled_path("sam3_src")
        if sam3_root.exists() and str(sam3_root) not in sys.path:
            sys.path.insert(0, str(sam3_root))
        importlib.import_module("sam3.model_builder")
        importlib.import_module("sam3.model.sam3_image_processor")

        gdino_root, gdino_snap = _resolve_grounding_paths()
        sam3_ckpt = resolve_model_subpath("sam3", "sam3", "sam3.pt")
        sam3_bpe = sam3_root / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"

        report.update(
            {
                "ok": True,
                "app_version": cfg.app_version,
                "frozen": is_frozen(),
                "bundle_root": str(get_bundle_root()),
                "app_dir": str(get_app_dir()),
                "icon_path": icon_path,
                "stylesheet_loaded": stylesheet_loaded,
                "window_icon_loaded": window_icon_loaded,
                "about_logo_loaded": about_logo_loaded,
                "about_qr_loaded": about_qr_loaded,
                "torch_version": torch.__version__,
                "cuda_available": bool(torch.cuda.is_available()),
                "transformers_version": transformers.__version__,
                "onnxruntime_version": onnxruntime.__version__,
                "onnxruntime_providers": list(onnxruntime.get_available_providers()),
                "sam3_imported": True,
                "sam3_source_root": str(sam3_root),
                "sam3_bpe_exists": sam3_bpe.exists(),
                "grounding_models_root": gdino_root,
                "grounding_snapshot_path": gdino_snap,
                "grounding_snapshot_exists": os.path.exists(gdino_snap),
                "sam3_checkpoint_path": str(sam3_ckpt),
                "sam3_checkpoint_exists": sam3_ckpt.exists(),
            }
        )

        if test_models:
            gdino = GroundingDINOModel(str(get_bundle_root()))
            done = threading.Event()
            load_status = {"ok": False}
            gdino_msgs: list[str] = []

            def _on_done(success: bool) -> None:
                load_status["ok"] = bool(success)
                done.set()

            gdino.loading_progress.connect(gdino_msgs.append)
            gdino.loading_finished.connect(_on_done)
            gdino.load()
            while not done.is_set():
                app.processEvents()
                done.wait(0.05)

            infer_ok = False
            if load_status["ok"] and gdino.is_loaded():
                res = gdino.infer(PILImage.new("RGB", (64, 64)), "person")
                infer_ok = res is not None
                gdino.unload()

            sam3 = SAM3Model()
            sam3_has_tracker = bool(sam3._checkpoint_has_tracker_weights())
            report["grounding_load_ok"] = load_status["ok"]
            report["grounding_infer_ok"] = infer_ok
            report["grounding_messages"] = gdino_msgs
            report["sam3_has_tracker_weights"] = sam3_has_tracker
            if not (load_status["ok"] and infer_ok and sam3_has_tracker):
                report["ok"] = False

        if not (
            stylesheet_loaded
            and window_icon_loaded
            and about_logo_loaded
            and about_qr_loaded
            and sam3_bpe.exists()
        ):
            report["ok"] = False

    except Exception:
        report["ok"] = False
        report["error"] = traceback.format_exc()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if report.get("ok") else 1


def main():
    self_test_out, self_test_models = _parse_self_test_args(sys.argv[1:])
    if self_test_out:
        sys.exit(_run_self_test(self_test_out, self_test_models))

    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QIcon

    from src.product_config import get_product_config
    from src.gui.main_window import MainWindow

    _set_windows_app_id()
    cfg = get_product_config()
    app = QApplication(sys.argv)
    app.setApplicationName(cfg.app_name)
    app.setApplicationVersion(cfg.app_version)
    app.setOrganizationName(cfg.organization)

    from src.gui.i18n import load_saved_language, tr
    load_saved_language()

    # 设置程序 logo（优先多尺寸 .ico，回退应用 PNG / 根目录 logo.png）
    for relpath in (cfg.icon_relpath, cfg.app_icon_relpath, cfg.logo_filename):
        candidate = resolve_bundled_path(relpath)
        if candidate.exists():
            app.setWindowIcon(QIcon(str(candidate)))
            break

    window = MainWindow()
    window.show()

    try:
        sys.exit(app.exec())
    except Exception as e:
        if is_openmp_duplicate_error(str(e)):
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(None, tr("app.startup_failed"), openmp_user_message())
        raise


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
