"""Light / dark / follow-the-system colours for the whole window.

How it works (the short version):
  * "light"  = the look the app always had (the normal style of your computer).
  * "dark"   = Qt's built-in "Fusion" style painted with a dark colour palette.
  * "system" = pick light or dark to match Windows (and follow it if you change it).
The choice is saved in the app's settings, so it is remembered next time.
"""
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QPalette
from PySide6.QtWidgets import QApplication

MODES = (("system", "Same as Windows"), ("light", "Light"), ("dark", "Dark"))


class _Bus(QObject):
    changed = Signal(bool)      # True when the window is now dark


bus = _Bus()
_state = {"mode": "system", "dark": False, "style": None}


def is_dark() -> bool:
    """True while the dark colours are in use."""
    return _state["dark"]


def _system_is_dark(app) -> bool:
    try:
        return app.styleHints().colorScheme() == Qt.ColorScheme.Dark
    except Exception:           # old Qt: no way to ask, so stay light
        return False


def dark_palette() -> QPalette:
    p = QPalette()
    c = QColor
    roles = {
        QPalette.Window: c(37, 37, 42), QPalette.WindowText: c(232, 232, 236),
        QPalette.Base: c(27, 27, 31), QPalette.AlternateBase: c(44, 44, 50),
        QPalette.Text: c(232, 232, 236), QPalette.Button: c(55, 55, 62),
        QPalette.ButtonText: c(232, 232, 236), QPalette.BrightText: c(255, 255, 255),
        QPalette.ToolTipBase: c(55, 55, 62), QPalette.ToolTipText: c(232, 232, 236),
        QPalette.PlaceholderText: c(140, 140, 150), QPalette.Highlight: c(99, 102, 241),
        QPalette.HighlightedText: c(255, 255, 255), QPalette.Link: c(129, 140, 248),
        QPalette.LinkVisited: c(167, 139, 250), QPalette.Light: c(80, 80, 90),
        QPalette.Midlight: c(66, 66, 74), QPalette.Mid: c(48, 48, 54),
        QPalette.Dark: c(20, 20, 24), QPalette.Shadow: c(0, 0, 0),
    }
    for role, colour in roles.items():
        p.setColor(role, colour)
    grey = c(125, 125, 135)
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, grey)
    p.setColor(QPalette.Disabled, QPalette.Highlight, c(70, 70, 80))
    return p


_DARK_SHEET = "QToolTip { color: #e8e8ec; background-color: #37373e; border: 1px solid #5a5a66; }"


def apply(mode: str):
    """Switch the whole app to 'system', 'light' or 'dark'."""
    app = QApplication.instance()
    if app is None:
        return
    if _state["style"] is None:
        _state["style"] = app.style().objectName()      # remember the normal look
    mode = mode if mode in dict(MODES) else "system"
    dark = _system_is_dark(app) if mode == "system" else mode == "dark"
    _state["mode"] = mode
    if dark:
        app.setStyle("Fusion")
        app.setPalette(dark_palette())
        app.setStyleSheet(_DARK_SHEET)
    else:
        app.setStyleSheet("")
        if _state["style"]:
            app.setStyle(_state["style"])
        app.setPalette(app.style().standardPalette())
    changed = dark != _state["dark"]
    _state["dark"] = dark
    bus.changed.emit(dark) if changed else None


def init(settings):
    """Call once, after QApplication exists and before the window is shown."""
    app = QApplication.instance()
    apply(str(settings.value("theme", "system")))
    try:                        # follow Windows when 'Same as Windows' is chosen
        app.styleHints().colorSchemeChanged.connect(lambda *_: _state["mode"] == "system" and apply("system"))
    except Exception:
        pass


def add_menu(window, settings):
    """Adds View > Theme > (Same as Windows / Light / Dark) to the window's menu bar."""
    menu = window.menuBar().addMenu("&View").addMenu("&Theme")
    group = QActionGroup(window)
    group.setExclusive(True)
    for key, label in MODES:
        act = QAction(label, window, checkable=True)
        act.setChecked(key == _state["mode"])

        def choose(_checked=False, key=key):
            settings.setValue("theme", key)
            apply(key)
        act.triggered.connect(choose)
        group.addAction(act)
        menu.addAction(act)
    return menu
