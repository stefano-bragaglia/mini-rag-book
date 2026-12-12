"""Ask the user a question in a dialog."""

from typing import TYPE_CHECKING
from typing import Literal

from PySide6.QtWidgets import QInputDialog
from PySide6.QtWidgets import QMessageBox

if TYPE_CHECKING:
    from PySide6.QtWidgets import QWidget

type Choice = Literal["first", "second", "cancel"]
"""What a confirmation ended with: the first button, the second, or Cancel (or Escape)."""


def confirm(parent: QWidget | None, message: str, detail: str, first: str, second: str) -> Choice:
    """Ask a question with two actions and a Cancel.

    :param parent: the window the dialog belongs to.
    :param message: the bold line.
    :param detail: the explanation.
    :param first: the title of the default button.
    :param second: the title of the second button.
    :return: ``"first"``, ``"second"`` or ``"cancel"``.
    """
    box = QMessageBox(QMessageBox.Icon.Question, "Character Bible", message, parent=parent)
    box.setInformativeText(detail)
    one = box.addButton(first, QMessageBox.ButtonRole.AcceptRole)
    two = box.addButton(second, QMessageBox.ButtonRole.DestructiveRole)
    box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(one)
    box.exec()
    clicked = box.clickedButton()
    if clicked is one:
        return "first"
    return "second" if clicked is two else "cancel"


def ask_text(parent: QWidget | None, message: str, button: str) -> str | None:
    """Ask for one line of text.

    :param parent: the window the dialog belongs to.
    :param message: the question.
    :param button: the title of the button that accepts.
    :return: what was typed, or ``None`` if the user cancelled or typed nothing.
    """
    dialog = QInputDialog(parent)
    dialog.setWindowTitle("Character Bible")
    dialog.setLabelText(message)
    dialog.setOkButtonText(button)
    if not dialog.exec():
        return None
    return dialog.textValue().strip() or None
