"""Unified runtime path resolution for source and PyInstaller frozen builds."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def is_frozen() -> bool:
    """Return True when running from a PyInstaller frozen executable."""
    return bool(getattr(sys, "frozen", False))


def get_bundle_root() -> Path:
    """Return root directory for read-only bundled assets and source resources.

    In PyInstaller 6 ``--onedir`` builds, ``sys._MEIPASS`` points to
    ``<app_dir>/_internal`` where bundled assets, QSS stylesheets, icons, and
    ``sam3_src`` live. In source mode this returns the repository root.
    """
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def get_app_dir() -> Path:
    """Return directory containing ``VisionForge.exe`` (or repo root in source mode).

    User-managed external directories such as ``models/`` live here.
    """
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def resolve_bundled_path(relpath: str | Path) -> Path:
    """Resolve a bundled read-only file/folder under bundle root with app-dir fallback."""
    rel = Path(relpath)
    if rel.is_absolute():
        return rel
    bundle_candidate = get_bundle_root() / rel
    if bundle_candidate.exists():
        return bundle_candidate
    app_candidate = get_app_dir() / rel
    if app_candidate.exists():
        return app_candidate
    return bundle_candidate


def iter_models_roots() -> list[Path]:
    """Return ordered, deduplicated candidate directories for ``models/``."""
    candidates: list[Path] = []
    env_dir = os.environ.get("VISIONFORGE_MODELS_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser().resolve())
    candidates.append((get_app_dir() / "models").resolve())
    candidates.append((Path.cwd() / "models").resolve())
    candidates.append((get_bundle_root() / "models").resolve())

    deduped: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        key = os.path.normcase(str(path))
        if key not in seen:
            seen.add(key)
            deduped.append(path)
    return deduped


def resolve_model_subpath(*parts: str) -> Path:
    """Resolve a subpath inside ``models/``, preferring external user locations.

    Searches candidate model roots in order and returns the first existing
    target. If none exists yet, returns the highest-priority root (normally
    ``<exe_dir>/models/<parts>``) so error messages point users to the right place.
    """
    roots = iter_models_roots()
    for root in roots:
        candidate = root.joinpath(*parts)
        if candidate.exists():
            return candidate
    return roots[0].joinpath(*parts)
