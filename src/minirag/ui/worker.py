"""Run slow work (a local model can take minutes) off the GUI thread, and hand the result back to it."""

from typing import TYPE_CHECKING
from typing import cast
from typing import override

from PySide6.QtCore import QObject
from PySide6.QtCore import QRunnable
from PySide6.QtCore import Qt
from PySide6.QtCore import QThreadPool
from PySide6.QtCore import Signal
from PySide6.QtCore import Slot

if TYPE_CHECKING:
    from collections.abc import Callable

_ACTIVE: set[object] = set()


class _Delivery(QObject):
    """Live on the GUI thread and call back from it when a worker has finished."""

    finished = Signal(object)

    def __init__(self, done: Callable[[object], None]) -> None:
        super().__init__()
        self._done = done
        self.finished.connect(self._deliver, Qt.ConnectionType.QueuedConnection)

    @Slot(object)
    def _deliver(self, result: object) -> None:
        _ACTIVE.discard(self)
        self._done(result)


class _Task(QRunnable):
    """Call a function on a pool thread and emit what it returned, or the exception it raised."""

    def __init__(self, work: Callable[[], object], delivery: _Delivery) -> None:
        super().__init__()
        self._work = work
        self._delivery = delivery

    @override
    def run(self) -> None:
        """Do the work; never let an exception escape the thread.

        If the window was closed while the work ran, the delivery object is gone and the result has nowhere to go.
        """
        try:
            result: object = self._work()
        except Exception as error:  # noqa: BLE001 - handed to the caller
            result = error
        try:
            self._delivery.finished.emit(result)
        except RuntimeError:
            return


def run_in_background[T](work: Callable[[], T], done: Callable[[T | Exception], None]) -> None:
    """Call ``work`` on a worker thread, then call ``done`` with its result on the GUI thread.

    An exception raised by ``work`` is passed to ``done`` as the result instead of being lost.

    :param work: the slow function.
    :param done: receives the result, or the exception; always runs on the GUI thread, where it may touch widgets.
    """
    delivery = _Delivery(cast("Callable[[object], None]", done))
    _ACTIVE.add(delivery)
    QThreadPool.globalInstance().start(_Task(work, delivery))
