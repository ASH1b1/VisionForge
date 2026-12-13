"""Pure helpers for classifying drag-and-drop filesystem paths."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Set, Tuple

VIDEO_EXTENSIONS: Set[str] = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv"}


def classify_dropped_paths(
    paths: Iterable[Path],
    image_extensions: Set[str],
) -> Tuple[str, List[Path]]:
    """Classify dropped paths into ("project" | "video" | "directory" | "images" | "none", paths).

    Priority:
    1. First `.gsproj` project file
    2. First video file
    3. First directory
    4. One or more supported image files (sorted)
    """
    raw = [Path(p) for p in paths]
    if not raw:
        return "none", []

    for p in raw:
        if p.is_file() and p.suffix.lower() == ".gsproj":
            return "project", [p]

    for p in raw:
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS:
            return "video", [p]

    for p in raw:
        if p.is_dir():
            return "directory", [p]

    exts = {e.lower() for e in image_extensions}
    images = sorted(
        (p for p in raw if p.is_file() and p.suffix.lower() in exts),
        key=lambda x: x.name.lower(),
    )
    if images:
        return "images", images

    return "none", []
