"""Start the Character Bible app: create the application, show the window, run the event loop."""

import sys
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from minirag.ui import theme
from minirag.ui.window import MainWindow

if TYPE_CHECKING:
    from minirag.appmodel import AppModel


def run(model: AppModel) -> int:
    """Open the window and run until the user quits.

    Edits made in other programs are picked up whenever the application becomes active again.

    :param model: what the window can do.
    :return: the exit status.
    """
    existing = QApplication.instance()
    app = existing if isinstance(existing, QApplication) else QApplication(sys.argv[:1])
    app.setApplicationName("Character Bible")
    theme.apply(app)
    window = MainWindow(model)

    def activated(state: Qt.ApplicationState) -> None:
        if state == Qt.ApplicationState.ApplicationActive:
            window.refresh_from_disk()

    app.applicationStateChanged.connect(activated)
    window.show()
    return app.exec()
