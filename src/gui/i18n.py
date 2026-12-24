"""Lightweight bilingual (en / zh_CN) i18n engine for VisionForge.

Importing this module does NOT require a running ``QApplication`` so non-GUI
helpers, worker threads, and unit tests can call ``tr(...)`` safely.
"""
from __future__ import annotations

from typing import Optional

from .translations import TRANSLATIONS

LANG_EN = "en"
LANG_ZH = "zh_CN"
DEFAULT_LANGUAGE = LANG_EN
SUPPORTED_LANGUAGES = (LANG_EN, LANG_ZH)

SETTINGS_ORG = "VisionForge"
SETTINGS_APP = "VisionForge"
SETTINGS_LANG_KEY = "ui/language"

_current_language: str = DEFAULT_LANGUAGE
_notifier = None
_qt_translator = None


def normalize_language(lang: Optional[str]) -> str:
    """Normalize arbitrary locale tags into a supported language code."""
    if not lang:
        return DEFAULT_LANGUAGE
    norm = str(lang).strip().lower().replace("-", "_")
    if norm in ("zh", "zh_cn", "zh_hans", "zh_sg", "chinese", "simplified_chinese"):
        return LANG_ZH
    if norm in ("en", "en_us", "en_gb", "english"):
        return LANG_EN
    return DEFAULT_LANGUAGE


def get_language() -> str:
    """Return the active UI language code (``"en"`` or ``"zh_CN"``)."""
    return _current_language


def is_chinese() -> bool:
    """Return True when Simplified Chinese is active."""
    return _current_language == LANG_ZH


def tr(key: str, **kwargs) -> str:
    """Translate ``key`` into the active language with optional format arguments."""
    table = TRANSLATIONS.get(_current_language) or TRANSLATIONS[DEFAULT_LANGUAGE]
    text = table.get(key)
    if text is None:
        text = TRANSLATIONS[LANG_EN].get(key, key)
    if kwargs:
        try:
            return text.format(**kwargs)
        except Exception:
            return text
    return text


def language_notifier():
    """Return the process-wide QObject emitting ``language_changed(str)``."""
    global _notifier
    if _notifier is None:
        from PySide6.QtCore import QObject, Signal

        class _LanguageNotifier(QObject):
            language_changed = Signal(str)

        _notifier = _LanguageNotifier()
    return _notifier


def _sync_qt_translator(lang: str) -> None:
    """Install or remove Qt's built-in translator so standard dialog buttons match."""
    global _qt_translator
    try:
        from PySide6.QtCore import QLibraryInfo, QTranslator
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is None:
            return
        if _qt_translator is not None:
            app.removeTranslator(_qt_translator)
            _qt_translator = None
        if lang == LANG_ZH:
            translator = QTranslator(app)
            trans_dir = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
            if translator.load("qtbase_zh_CN", trans_dir):
                app.installTranslator(translator)
                _qt_translator = translator
    except Exception:
        pass


def set_language(lang: str, *, persist: bool = True) -> str:
    """Switch active UI language, optionally persisting to QSettings."""
    global _current_language
    target = normalize_language(lang)
    changed = target != _current_language
    _current_language = target

    if persist:
        try:
            from PySide6.QtCore import QSettings

            settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
            settings.setValue(SETTINGS_LANG_KEY, target)
            settings.sync()
        except Exception:
            pass

    _sync_qt_translator(target)

    if changed and _notifier is not None:
        _notifier.language_changed.emit(target)
    return target


def load_saved_language() -> str:
    """Load persisted language preference from QSettings (defaults to English)."""
    saved = DEFAULT_LANGUAGE
    try:
        from PySide6.QtCore import QSettings

        settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
        saved = settings.value(SETTINGS_LANG_KEY, DEFAULT_LANGUAGE)
    except Exception:
        saved = DEFAULT_LANGUAGE
    return set_language(str(saved) if saved is not None else DEFAULT_LANGUAGE, persist=False)
