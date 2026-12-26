"""Custom PyInstaller hook for numpy that reads runtime numpy.__version__.

Prevents stale duplicate .dist-info directories (e.g. an orphan numpy-1.26.4.dist-info
alongside conda-installed numpy 2.2.6) from causing PyInstaller's built-in hook-numpy
to misdetect numpy < 2.0 and exclude numpy.f2py (which breaks scipy's `from numpy import *`).
"""
from __future__ import annotations

from pathlib import Path

import numpy
from PyInstaller import compat
from PyInstaller.utils.hooks import (
    collect_delvewheel_libs_directory,
    collect_dynamic_libs,
    collect_submodules,
)

_parts = numpy.__version__.split(".")
_actual_ver = (int(_parts[0]), int(_parts[1]))

binaries = collect_dynamic_libs("numpy")
datas = []

_site_dir = Path(numpy.__file__).resolve().parent.parent
if compat.is_win and (_site_dir / "numpy.libs").exists():
    datas, binaries = collect_delvewheel_libs_directory(
        "numpy", datas=datas, binaries=binaries
    )

excludedimports = [
    "scipy",
    "pytest",
    "nose",
    "f2py",
    "setuptools",
    "distutils",
    "numpy.distutils",
]

if _actual_ver >= (2, 0):
    hiddenimports = [
        "numpy._core._dtype_ctypes",
        "numpy._core._multiarray_tests",
        "numpy._core.tests._natype",
    ] + collect_submodules("numpy.f2py")
else:
    hiddenimports = [
        "numpy.core._dtype_ctypes",
        "numpy.core._multiarray_tests",
    ]
    excludedimports.append("numpy.f2py")
