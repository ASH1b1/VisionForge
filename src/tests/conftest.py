"""Session fixtures. Bootstrap env before any test imports torch / cv2."""
from __future__ import annotations

import pytest

from src.gui.i18n import LANG_EN, set_language
from src.runtime_env import bootstrap_runtime_env

bootstrap_runtime_env()


@pytest.fixture(autouse=True)
def _reset_language():
    set_language(LANG_EN, persist=False)
    yield
    set_language(LANG_EN, persist=False)
