"""Process-wide env bootstrap.

MUST run before import torch / cv2 / sam3 / transformers.
Do not set these variables in model files; setdefault cannot run after OpenMP loads.
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path


def _preload_modern_vc_runtime() -> None:
    """Preload modern VC++ 14.44+ runtime before PySide6/shiboken6 loads older 14.29 DLLs.

    PySide6 6.6.0 bundles VS 2019 MSVCP140.dll (14.29), whereas modern onnxruntime
    wheels require VS 2022 17.10+ MSVCP140.dll (>=14.40) for constexpr std::mutex.
    """
    if sys.platform != "win32":
        return

    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass))
        candidates.append(Path(sys.executable).resolve().parent)
    else:
        candidates.append(Path(sys.prefix) / "Library" / "bin")
        candidates.append(Path(sys.prefix))

    vc_dir = next((c for c in candidates if (c / "msvcp140.dll").exists()), None)
    if vc_dir is None:
        return

    for dll_name in (
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "msvcp140.dll",
        "msvcp140_1.dll",
        "msvcp140_2.dll",
    ):
        dll_path = vc_dir / dll_name
        if dll_path.exists():
            try:
                ctypes.WinDLL(str(dll_path))
            except OSError:
                pass


def bootstrap_runtime_env() -> None:
    # Must run before import torch / PySide6 / onnxruntime. Do not set these in model files.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    _preload_modern_vc_runtime()


def is_openmp_duplicate_error(text: str) -> bool:
    t = (text or "").upper().replace(" ", "")
    return "OMP" in t and "ERROR#15" in t


def openmp_user_message() -> str:
    return (
        "Duplicate OpenMP runtime detected (OMP Error #15). "
        "This happens when PyTorch and SAM3 each bundle an OpenMP DLL — do not delete DLLs manually. "
        "Launch via start.bat or ensure runtime_env.bootstrap_runtime_env() runs first.\n\n"
        "检测到重复加载 OpenMP（OMP Error #15）。"
        "这是 PyTorch 与 SAM3 各带一份运行库导致的，不要手动删除 DLL。"
        "请从「启动.bat」/ start.bat 或确保已调用 runtime_env 垫片后重试。"
    )
