"""Give the window one look on every platform: a Fusion base and a style sheet that follows the system palette."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication

STYLE = """
* { font-size: 13px; }
QToolBar { border: 0; padding: 8px 12px; spacing: 6px; }
QToolBar QToolButton { padding: 6px 14px; border-radius: 7px; border: 1px solid transparent; }
QToolBar QToolButton:hover { background: palette(midlight); }
QLineEdit { border: 1px solid palette(mid); border-radius: 8px; padding: 6px 10px; background: palette(base); }
QLineEdit:focus { border: 1px solid palette(highlight); }
QListWidget { border: 0; border-right: 1px solid palette(midlight); padding: 8px; outline: 0; background: palette(base); }
QListWidget::item { padding: 8px 10px; border-radius: 6px; margin: 1px 0; }
QListWidget::item:selected { background: palette(highlight); color: palette(highlighted-text); }
QLabel#title { font-size: 22px; font-weight: 600; }
QPushButton { padding: 7px 16px; border-radius: 7px; border: 1px solid palette(mid); background: palette(button); }
QPushButton:hover { background: palette(midlight); }
QPushButton:checked { border-color: palette(highlight); background: palette(midlight); }
QPushButton:disabled { color: palette(mid); border-color: palette(midlight); }
QPushButton#primary { background: palette(highlight); color: palette(highlighted-text); border-color: palette(highlight); }
QPushButton#primary:disabled { background: palette(button); color: palette(mid); border-color: palette(midlight); }
QTabWidget::pane { border: 1px solid palette(midlight); border-radius: 8px; top: -1px; }
QTabBar::tab { padding: 8px 18px; border: 0; border-bottom: 2px solid transparent; color: palette(mid); }
QTabBar::tab:selected { border-bottom: 2px solid palette(highlight); color: palette(text); }
QPlainTextEdit, QTextBrowser { border: 0; padding: 14px; background: palette(base); }
QMenu { background: palette(base); border: 1px solid palette(mid); border-radius: 8px; padding: 6px; }
QMenu::item { padding: 7px 14px 7px 12px; border-radius: 5px; min-width: 190px; }
QMenu::item:selected { background: palette(highlight); color: palette(highlighted-text); }
QSplitter::handle:horizontal { background: palette(midlight); width: 1px; }
QStatusBar, QStatusBar QLabel { color: palette(text); }
"""


def apply(app: QApplication) -> None:
    """Apply the look to the whole application.

    :param app: the running application.
    """
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
