"""Draw the cast map: one dot per character, coloured by group, clickable."""

from typing import TYPE_CHECKING
from typing import override

from PySide6.QtCore import QPointF
from PySide6.QtCore import Qt
from PySide6.QtCore import Signal
from PySide6.QtGui import QColor
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QWidget

from minirag.appmodel import scale_points

if TYPE_CHECKING:
    from collections.abc import Sequence

    from PySide6.QtGui import QMouseEvent
    from PySide6.QtGui import QPaintEvent

    from minirag.bible import MapPoint

DOT = 7.0
HIT = 14.0
LABEL_ROOM = 120.0  # space kept free on the right, so that the last label is not cut off
COLOURS = ("#2f6fed", "#f08c00", "#2f9e44", "#d6336c", "#7048e8", "#0c8599")


class MapView(QWidget):
    """Show characters as dots; clicking one emits its file.

    :param points: the characters to draw.
    """

    selected = Signal(str)

    def __init__(self, points: Sequence[MapPoint], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.points = list(points)
        self.setMinimumSize(520, 380)

    def positions(self) -> list[tuple[float, float]]:
        """Return where each dot is, in this widget's coordinates.

        :return: one ``(x, y)`` per point.
        """
        return scale_points([(p.x, p.y) for p in self.points], self.width() - LABEL_ROOM, self.height())

    @override
    def paintEvent(self, event: QPaintEvent) -> None:
        """Draw every dot with its label."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for point, (x, y) in zip(self.points, self.positions(), strict=True):
            painter.setBrush(QColor(COLOURS[point.group % len(COLOURS)]))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(x, y), DOT, DOT)
            painter.setPen(self.palette().text().color())
            painter.drawText(QPointF(x + DOT + 4, y + 4), point.name)
        painter.end()

    @override
    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Select the character under the pointer, if there is one."""
        click = event.position()
        for point, (x, y) in zip(self.points, self.positions(), strict=True):
            if abs(click.x() - x) <= HIT and abs(click.y() - y) <= HIT:
                self.selected.emit(point.path)
                return
