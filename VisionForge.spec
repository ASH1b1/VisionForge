# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for VisionForge Windows desktop builds (CPU & CUDA 12.1)."""

import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules, copy_metadata

REPO_ROOT = Path(SPECPATH).resolve()
SAM3_SRC = REPO_ROOT / "sam3_src"
VARIANT = os.environ.get("VISIONFORGE_VARIANT", "cpu").strip().lower()
DIST_NAME = os.environ.get("VISIONFORGE_DIST_NAME", "VisionForge").strip() or "VisionForge"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SAM3_SRC) not in sys.path:
    sys.path.insert(0, str(SAM3_SRC))


def _safe_copy_metadata(pkg_name: str):
    try:
        return copy_metadata(pkg_name)
    except Exception:
        return []


def _collect_sam3_datas():
    """Bundle sam3_src Python/YAML/asset/license files under sam3_src/... for runtime discovery."""
    collected = []
    license_file = SAM3_SRC / "LICENSE"
    if license_file.exists():
        collected.append((str(license_file), "sam3_src"))

    skip_dirs = {"__pycache__", "eval", "agent", "tests"}
    sam3_pkg = SAM3_SRC / "sam3"
    if sam3_pkg.exists():
        for root, dirs, files in os.walk(sam3_pkg):
            dirs[:] = [d for d in dirs if d not in skip_dirs]
            root_path = Path(root)
            rel_dir = root_path.relative_to(REPO_ROOT)
            for fname in files:
                lower = fname.lower()
                if lower.endswith((".pyc", ".pyo", ".tiff", ".tif")):
                    continue
                if lower.endswith((".py", ".yaml", ".yml", ".gz", ".txt", ".json")):
                    collected.append((str(root_path / fname), str(rel_dir)))
    return collected


def _collect_sam3_hiddenimports():
    """Collect runtime sam3 submodules while skipping optional training/eval/triton extras."""
    mods = [
        "sam3",
        "sam3.logger",
        "sam3.model_builder",
        "sam3.model.sam3_image_processor",
        "sam3.train",
        "sam3.train.masks_ops",
    ]
    for prefix in ("sam3.model", "sam3.sam", "sam3.perflib"):
        try:
            for sub in collect_submodules(prefix):
                if any(
                    bad in sub
                    for bad in (".tests", ".triton", ".fa3", "eval", "agent")
                ):
                    continue
                mods.append(sub)
        except Exception:
            pass
    return sorted(set(mods))


datas = [
    (str(REPO_ROOT / "assets" / "visionforge.ico"), "assets"),
    (str(REPO_ROOT / "assets" / "公众号.png"), "assets"),
    (str(REPO_ROOT / "assets" / "logo-horizontal.png"), "assets"),
    (str(REPO_ROOT / "logo.png"), "."),
    (str(REPO_ROOT / "LICENSE"), "."),
    (str(REPO_ROOT / "NOTICE"), "."),
    (str(REPO_ROOT / "src" / "gui" / "resources" / "app_icon.png"), "src/gui/resources"),
    (str(REPO_ROOT / "src" / "gui" / "resources" / "check_white.png"), "src/gui/resources"),
    (str(REPO_ROOT / "src" / "gui" / "styles" / "archival_paper.qss"), "src/gui/styles"),
    (str(REPO_ROOT / "src" / "gui" / "styles" / "product_shell.qss"), "src/gui/styles"),
    (str(REPO_ROOT / "src" / "gui" / "styles" / "vscode_dark.qss"), "src/gui/styles"),
]
datas += _collect_sam3_datas()

import numpy as _np_build
_ACTUAL_NUMPY_DIST_NAME = f"numpy-{_np_build.__version__}.dist-info"
_ACTUAL_NUMPY_DIST_INFO = _ACTUAL_NUMPY_DIST_NAME.lower()
_ACTUAL_NUMPY_DIST_DIR = Path(_np_build.__file__).resolve().parent.parent / _ACTUAL_NUMPY_DIST_NAME
if _ACTUAL_NUMPY_DIST_DIR.exists():
    datas.append((str(_ACTUAL_NUMPY_DIST_DIR), _ACTUAL_NUMPY_DIST_NAME))

for _pkg in (
    "transformers",
    "huggingface-hub",
    "tokenizers",
    "safetensors",
    "torch",
    "torchvision",
    "tqdm",
    "regex",
    "requests",
    "packaging",
    "filelock",
    "PyYAML",
    "numpy",
    "Pillow",
    "timm",
    "einops",
    "ftfy",
    "scipy",
    "iopath",
    "onnxruntime",
):
    datas += _safe_copy_metadata(_pkg)

hiddenimports = [
    "iopath",
    "iopath.common.file_io",
    "portalocker",
    "einops",
    "ftfy",
    "regex",
    "timm",
    "timm.layers",
    "psutil",
    "pkg_resources",
    "pycocotools",
    "pycocotools.mask",
    "pycocotools._mask",
    "scipy",
    "scipy.ndimage",
    "scipy.optimize",
    "scipy.sparse",
    "onnxruntime",
    "onnxruntime.capi._pybind_state",
    "transformers.models.auto",
    "transformers.models.swin",
    "transformers.models.bert",
]
hiddenimports += _collect_sam3_hiddenimports()
try:
    hiddenimports += collect_submodules("transformers.models.grounding_dino")
except Exception:
    hiddenimports.append("transformers.models.grounding_dino")

excludes = [
    # Unrelated packages potentially present in developer environments
    "fastai",
    "fastcore",
    "fastdownload",
    "fastlite",
    "fastprogress",
    "fasttransform",
    "python_fasthtml",
    "spacy",
    "spacy_legacy",
    "spacy_loggers",
    "thinc",
    "blis",
    "cymem",
    "preshed",
    "murmurhash",
    "srsly",
    "wasabi",
    "weasel",
    "catalogue",
    "confection",
    "GDAL",
    "osgeo",
    "geopandas",
    "rasterio",
    "pyogrio",
    "pyproj",
    "shapely",
    "affine",
    "cligj",
    "matplotlib",
    "mpl_toolkits",
    "pandas",
    "sklearn",
    "scikit_learn",
    "openai",
    "dashscope",
    "uvicorn",
    "starlette",
    "fastapi",
    "httpx",
    "httpcore",
    "httptools",
    "aiohttp",
    "websockets",
    "watchfiles",
    "peft",
    "accelerate",
    "pytest",
    "pytest_qt",
    "_pytest",
    "pluggy",
    "iniconfig",
    "git_filter_repo",
    "typer",
    "rich",
    "Pygments",
    "IPython",
    "jupyter",
    "notebook",
    "tkinter",
    "_tkinter",
    "tcl",
    "tk",
    "FixTk",
    # Unused heavy PySide6 / Qt6 modules
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel",
    "PySide6.QtWebSockets",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQuick3D",
    "PySide6.QtQuickControls2",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DAnimation",
    "PySide6.Qt3DExtras",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtSpatialAudio",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtGraphs",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtDesigner",
    "PySide6.QtUiTools",
    "PySide6.QtHelp",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtLocation",
    "PySide6.QtRemoteObjects",
    "PySide6.QtScxml",
    "PySide6.QtSensors",
    "PySide6.QtSerialBus",
    "PySide6.QtSerialPort",
    "PySide6.QtStateMachine",
    "PySide6.QtTextToSpeech",
    "PySide6.QtHttpServer",
    "PySide6.QtNetworkAuth",
]

def _collect_modern_vc_runtime_binaries():
    """Bundle modern VC++ 14.44+ runtime DLLs into _internal root for PySide6 + onnxruntime."""
    dll_names = (
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "vcruntime140_threads.dll",
        "msvcp140.dll",
        "msvcp140_1.dll",
        "msvcp140_2.dll",
        "msvcp140_atomic_wait.dll",
        "msvcp140_codecvt_ids.dll",
    )
    search_dirs = [Path(sys.prefix) / "Library" / "bin", Path(sys.prefix)]
    bins = []
    seen = set()
    for d in search_dirs:
        if not d.exists():
            continue
        for name in dll_names:
            key = name.lower()
            if key in seen:
                continue
            cand = d / name
            if cand.exists():
                seen.add(key)
                bins.append((str(cand), "."))
    return bins


def _collect_conda_mkl_binaries():
    """Include dynamically loaded Intel MKL DLLs when numpy links against conda MKL BLAS."""
    lib_bin = Path(sys.prefix) / "Library" / "bin"
    if not lib_bin.exists():
        return []
    mkl_rt = list(lib_bin.glob("mkl_rt*.dll"))
    if not mkl_rt:
        return []
    patterns = (
        "mkl_rt*.dll",
        "mkl_core*.dll",
        "mkl_intel_thread*.dll",
        "mkl_sequential*.dll",
        "mkl_def*.dll",
        "mkl_avx2*.dll",
        "mkl_avx512*.dll",
        "mkl_avx10*.dll",
        "mkl_mc3*.dll",
        "mkl_vml_def*.dll",
        "mkl_vml_avx2*.dll",
        "mkl_vml_avx512*.dll",
        "mkl_vml_avx10*.dll",
        "mkl_vml_mc3*.dll",
        "mkl_vml_cmpt*.dll",
    )
    bins = []
    seen = set()
    for pat in patterns:
        for dll in lib_bin.glob(pat):
            key = dll.name.lower()
            if key not in seen:
                seen.add(key)
                bins.append((str(dll), "."))
    return bins


a = Analysis(
    [str(REPO_ROOT / "src" / "main.py")],
    pathex=[str(REPO_ROOT), str(SAM3_SRC)],
    binaries=_collect_modern_vc_runtime_binaries() + _collect_conda_mkl_binaries(),
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[str(REPO_ROOT / "packaging" / "pyi_hooks")],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

_DROP_EXTENSIONS = (".lib", ".pdb", ".exp", ".a")
_DROP_QT_PREFIXES = (
    "qt6webengine",
    "qt6quick",
    "qt6qml",
    "qt63d",
    "qt6pdf",
    "qt6multimedia",
    "qt6charts",
    "qt6designer",
    "qt6sql",
    "qt6bluetooth",
    "qt6location",
    "qt6positioning",
    "qt6sensors",
    "qt6serial",
    "qt6texttospeech",
    "qt6datavisualization",
    "qt6graphs",
    "qt6virtualkeyboard",
    "qt6httpserver",
    "qt6websockets",
    "qt6webchannel",
    "qt6scxml",
    "qt6remoteobjects",
    "qt6statemachine",
    "qt6spatialaudio",
    "opengl32sw.dll",
)
_DROP_CUDA_PREFIXES = (
    "torch_cuda",
    "cublas",
    "cudnn",
    "cusparse",
    "cufft",
    "curand",
    "cusolver",
    "nvrtc",
    "nvjitlink",
    "cudart",
)


_EXCLUDED_DIST_NAMES = {
    name.lower().replace("-", "_")
    for name in excludes
    if "." not in name
}


def _should_keep_entry(dest_name: str, src_path: str) -> bool:
    dest_norm = dest_name.replace("\\", "/").lower()
    src_norm = (src_path or "").replace("\\", "/").lower()
    base = dest_norm.rsplit("/", 1)[-1]
    top_dir = dest_norm.split("/", 1)[0]

    # Drop orphan numpy .dist-info folders that disagree with actual numpy.__version__
    if top_dir.startswith("numpy-") and top_dir.endswith(".dist-info"):
        if top_dir != _ACTUAL_NUMPY_DIST_INFO:
            return False

    # Strip .dist-info metadata of excluded packages so transformers/torch
    # importlib.metadata checks do not falsely assume excluded packages exist
    if top_dir.endswith(".dist-info"):
        dist_pkg = top_dir.split("-", 1)[0].replace("-", "_")
        if dist_pkg in _EXCLUDED_DIST_NAMES:
            return False

    # Strip duplicate older VC++ 14.29 copies bundled inside PySide6/shiboken6/decord subfolders
    if "/" in dest_norm and (base.startswith("msvcp140") or base.startswith("vcruntime140")):
        return False

    # Strip static compile-time libraries & debug symbols (~760 MB in torch/lib)
    if base.endswith(_DROP_EXTENSIONS) or src_norm.endswith(_DROP_EXTENSIONS):
        return False

    # Strip PyTorch C++ headers (~80 MB)
    if "/torch/include/" in f"/{dest_norm}" or "/torch/include/" in src_norm:
        return False

    # Strip unused Qt WebEngine / QML / 3D / Multimedia / software GL assets
    if base.startswith(_DROP_QT_PREFIXES):
        return False
    if "qtwebengine_locales" in dest_norm or "qtwebengine" in base:
        return False
    if dest_norm.endswith("icudtl.dat"):
        return False

    # Keep only Chinese & English Qt base translations
    if "/translations/" in f"/{dest_norm}" and base.endswith(".qm"):
        if not (base.startswith("qtbase_zh") or base.startswith("qt_zh") or base.startswith("qtbase_en")):
            return False

    # On CPU variant, strip any accidental CUDA runtime DLLs
    if VARIANT == "cpu" and base.startswith(_DROP_CUDA_PREFIXES):
        return False

    return True


a.binaries = [item for item in a.binaries if _should_keep_entry(item[0], item[1])]
a.datas = [item for item in a.datas if _should_keep_entry(item[0], item[1])]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VisionForge",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(REPO_ROOT / "assets" / "visionforge.ico"),
    version=str(REPO_ROOT / "packaging" / "file_version_info.txt"),
    contents_directory="_internal",
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=DIST_NAME,
)
