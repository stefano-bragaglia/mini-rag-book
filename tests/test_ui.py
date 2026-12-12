"""Drive the real Qt window, offscreen, with the real model underneath."""

import os
import time
import unittest
from collections.abc import Callable
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.*=false")

from PySide6.QtCore import QBuffer
from PySide6.QtCore import QPoint
from PySide6.QtCore import Qt
from PySide6.QtCore import QThreadPool
from PySide6.QtCore import QTimer
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from PySide6.QtWidgets import QLabel
from PySide6.QtWidgets import QMessageBox

from minirag.llm import ScriptedChat
from minirag.ui import app as app_module
from minirag.ui import theme
from minirag.ui import window as window_module
from minirag.ui import worker as worker_module
from minirag.ui.dialogs import ask_text
from minirag.ui.dialogs import confirm
from minirag.ui.mapview import MapView
from minirag.ui.window import MainWindow
from minirag.ui.window import embedder_note
from minirag.ui.window import make_text
from minirag.ui.window import mark
from minirag.ui.worker import run_in_background
from tests.test_app import make_model

APP = QApplication.instance() or QApplication([])


def wait_for(condition: Callable[[], object], seconds: float = 10.0) -> None:
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        QApplication.processEvents()
        QThreadPool.globalInstance().waitForDone(10)
    assert condition(), "timed out"


def launch(llm: ScriptedChat | None = None) -> MainWindow:
    window = MainWindow(make_model(llm=llm))
    window.show()
    return window


def png() -> bytes:
    image = QImage(4, 4, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.red)
    buffer = QBuffer()
    buffer.open(QBuffer.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    return bytes(buffer.data())


def click_later(label: str) -> None:
    """Press the button of the modal dialog that is open, once the dialog's event loop runs."""

    def press() -> None:
        box = APP.activeModalWidget()
        assert isinstance(box, QMessageBox)
        next(b for b in box.buttons() if b.text() == label).click()

    QTimer.singleShot(50, press)


class LaunchTests(unittest.TestCase):
    def test_window_opens_on_the_first_character(self) -> None:
        window = launch()
        self.assertEqual(window.sidebar.count(), 8)
        self.assertEqual(window.sidebar.currentRow(), 0)
        self.assertEqual(window.current.path, window.rows[0][0])
        self.assertIn(window.current.name, window.editor.toPlainText())
        self.assertEqual(window.name_label.text(), window.current.name)

    def test_the_tab_decides_between_search_and_ask(self) -> None:
        window = launch()
        self.assertEqual((window.mode, window.search.placeholderText()), ("search", "Search characters"))
        window.tabs.setCurrentIndex(1)
        self.assertEqual((window.mode, window.search.placeholderText()), ("ask", "Ask about the cast"))
        window.tabs.setCurrentIndex(2)
        self.assertEqual(window.mode, "search")

    def test_an_empty_vault_opens_empty(self) -> None:
        model = make_model()
        for path, _ in model.listing():
            (model.bible.folder / path).unlink()
        model.sync()
        window = MainWindow(model)
        self.assertIsNone(window.current)
        self.assertEqual(window.sidebar.count(), 0)

    def test_clicking_the_sidebar_opens_that_character(self) -> None:
        window = launch()
        window.sidebar.setCurrentRow(2)
        self.assertEqual(window.current.path, window.rows[2][0])


class SearchTests(unittest.TestCase):
    def test_typing_marks_matches_and_opens_the_best(self) -> None:
        window = launch()
        window.search.setText("who takes bribes?")
        self.assertTrue(window.matched)
        self.assertEqual(window.current.path, window.result.paths[0])
        self.assertTrue(window.editor.extraSelections())
        marked = [i for i in range(window.sidebar.count()) if window.sidebar.item(i).font().bold()]
        self.assertEqual(len(marked), len(window.matched))

    def test_empty_search_clears_the_marks(self) -> None:
        window = launch()
        window.search.setText("bribes")
        window.search.setText("  ")
        self.assertEqual(window.matched, set())

    def test_typing_in_ask_mode_waits_for_enter(self) -> None:
        window = launch()
        window.tabs.setCurrentIndex(1)
        window.search.setText("bribes")
        self.assertEqual(window.matched, set())

    def test_enter_asks_the_model_and_shows_the_answer(self) -> None:
        window = launch(ScriptedChat(["Marek Holt takes bribes [1]."]))
        window.tabs.setCurrentIndex(1)
        window.search.setText("Who takes bribes?")
        window.search.returnPressed.emit()
        wait_for(lambda: "Marek Holt takes bribes" in window.answer.toPlainText())
        self.assertEqual(window.tabs.currentIndex(), 1)
        self.assertTrue(window.matched)

    def test_an_empty_question_is_ignored(self) -> None:
        window = launch()
        window.ask("")
        self.assertNotIn("Thinking", window.answer.toPlainText())

    def test_a_failing_model_is_reported_not_raised(self) -> None:
        window = launch()
        window.tabs.setCurrentIndex(1)
        window.search.setText("Who?")
        window.search.returnPressed.emit()
        wait_for(lambda: "Could not answer" in window.answer.toPlainText())

    def test_enter_in_search_mode_searches(self) -> None:
        window = launch()
        window.search.blockSignals(True)
        window.search.setText("bribes")
        window.search.blockSignals(False)
        window.search.returnPressed.emit()
        self.assertTrue(window.matched)


class EditTests(unittest.TestCase):
    def test_typing_enables_save_and_save_writes_the_file(self) -> None:
        window = launch()
        self.assertFalse(window.save_button.isEnabled())
        window.editor.appendPlainText("## Habit\nHums.")
        self.assertTrue(window.save_button.isEnabled())
        window.save_button.click()
        self.assertFalse(window.save_button.isEnabled())
        self.assertIn("Hums.", (window.model.bible.folder / window.current.path).read_text())

    def test_saving_a_new_name_updates_the_sidebar(self) -> None:
        window = launch()
        window.editor.setPlainText("---\nname: Zed\n---\n\n## Role\nx\n")
        window.editor.document().setModified(True)
        self.assertTrue(window.save())
        self.assertIn("Zed", [window.sidebar.item(i).text() for i in range(window.sidebar.count())])

    def test_conflict_keep_mine_overwrites(self) -> None:
        window = launch()
        path = window.current.path
        (window.model.bible.folder / path).write_text("changed elsewhere\n")
        window.editor.setPlainText("mine\n")
        with patch.object(window_module, "confirm", return_value="first"):
            self.assertTrue(window.save())
        self.assertEqual((window.model.bible.folder / path).read_text(), "mine\n")

    def test_conflict_load_disk_discards_edits(self) -> None:
        window = launch()
        path = window.current.path
        (window.model.bible.folder / path).write_text("---\nname: Theirs\n---\n\n## Role\nx\n")
        window.editor.setPlainText("mine\n")
        with patch.object(window_module, "confirm", return_value="second"):
            self.assertFalse(window.save())
        self.assertEqual(window.current.name, "Theirs")
        self.assertFalse(window.editor.document().isModified())

    def test_conflict_cancel_keeps_the_edits(self) -> None:
        window = launch()
        (window.model.bible.folder / window.current.path).write_text("changed elsewhere\n")
        window.editor.setPlainText("mine\n")
        with patch.object(window_module, "confirm", return_value="cancel"):
            self.assertFalse(window.save())
        self.assertEqual(window.editor.toPlainText(), "mine\n")

    def test_leaving_with_unsaved_edits_asks(self) -> None:
        window = launch()
        window.editor.appendPlainText("x")
        with patch.object(window_module, "confirm", return_value="cancel"):
            self.assertFalse(window.leave())
        with patch.object(window_module, "confirm", return_value="second"):
            self.assertTrue(window.leave())

    def test_cancelling_keeps_the_current_character_when_clicking_another(self) -> None:
        window = launch()
        first = window.current.path
        window.editor.appendPlainText("x")
        with patch.object(window_module, "confirm", return_value="cancel"):
            window.sidebar.setCurrentRow(3)
        self.assertEqual(window.current.path, first)
        self.assertEqual(window.sidebar.currentRow(), 0)

    def test_saving_before_leaving(self) -> None:
        window = launch()
        window.editor.appendPlainText("## Habit\nHums.")
        with patch.object(window_module, "confirm", return_value="first"):
            window.sidebar.setCurrentRow(1)
        self.assertEqual(window.current.path, window.rows[1][0])

    def test_closing_with_unsaved_edits_can_be_cancelled(self) -> None:
        window = launch()
        window.editor.appendPlainText("x")
        with patch.object(window_module, "confirm", return_value="cancel"):
            self.assertFalse(window.close())
        with patch.object(window_module, "confirm", return_value="second"):
            self.assertTrue(window.close())

    def test_new_character_creates_and_opens_it(self) -> None:
        window = launch()
        with patch.object(window_module, "ask_text", return_value="Zed Quill"):
            window.new_character()
        self.assertEqual(window.current.name, "Zed Quill")
        self.assertEqual(window.sidebar.count(), 9)

    def test_new_character_cancelled(self) -> None:
        window = launch()
        with patch.object(window_module, "ask_text", return_value=None):
            window.new_character()
        self.assertEqual(window.sidebar.count(), 8)

    def test_edits_made_elsewhere_are_picked_up(self) -> None:
        window = launch()
        folder = window.model.bible.folder
        window.refresh_from_disk()  # nothing changed: nothing happens
        (folder / window.current.path).write_text("---\nname: Renamed\n---\n\n## Role\nx\n")
        window.refresh_from_disk()
        self.assertEqual(window.current.name, "Renamed")
        (folder / window.current.path).unlink()
        window.refresh_from_disk()
        self.assertIsNone(window.current)

    def test_edits_made_elsewhere_do_not_clobber_unsaved_edits(self) -> None:
        window = launch()
        window.editor.setPlainText("mine\n")
        window.editor.document().setModified(True)
        (window.model.bible.folder / window.current.path).write_text("---\nname: Other\n---\n\n## Role\nx\n")
        window.refresh_from_disk()
        self.assertEqual(window.editor.toPlainText(), "mine\n")
        self.assertIn("saving will ask", window.statusBar().currentMessage())

    def test_a_new_file_elsewhere_appears_in_the_list(self) -> None:
        window = launch()
        (window.model.bible.folder / "new-one.md").write_text("---\nname: New One\n---\n\n## Role\nx\n")
        window.refresh_from_disk()
        self.assertEqual(window.sidebar.count(), 9)


class SheetTests(unittest.TestCase):
    def test_similar_menu_lists_and_opens(self) -> None:
        window = launch()
        window.similar_menu.aboutToShow.emit()
        actions = window.similar_menu.actions()
        self.assertEqual(len(actions), 5)
        self.assertRegex(actions[0].text(), r"^.+\t\d\.\d\d$")
        actions[0].trigger()
        self.assertNotEqual(window.current.path, window.rows[0][0])

    def test_similar_menu_is_empty_without_a_character(self) -> None:
        window = launch()
        window.current = None
        window.fill_similar()
        self.assertEqual(window.similar_menu.actions(), [])

    def test_map_dialog_and_selection(self) -> None:
        window = launch()
        window.show_map()
        view = window.dialog.findChild(MapView)
        view.resize(600, 400)
        self.assertFalse(view.grab().isNull())
        x, y = view.positions()[2]
        QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=QPoint(round(x), round(y)))
        self.assertEqual(window.current.path, view.points[2].path)
        self.assertFalse(window.dialog.isVisible())

    def test_every_label_fits_inside_the_map(self) -> None:
        window = launch()
        window.show_map()
        view = window.dialog.findChild(MapView)
        view.resize(600, 400)
        widest = max(len(p.name) for p in view.points) * 8
        self.assertTrue(all(x + widest < view.width() for x, _ in view.positions()))

    def test_clicking_empty_space_on_the_map_selects_nothing(self) -> None:
        window = launch()
        window.show_map()
        view = window.dialog.findChild(MapView)
        view.resize(600, 400)
        before = window.current.path
        QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=QPoint(2, 2))
        self.assertEqual(window.current.path, before)

    def test_check_runs_in_the_background(self) -> None:
        window = launch(ScriptedChat(lambda _m: '{"issues": []}'))
        window.show_check()
        wait_for(window.busy.isHidden)
        self.assertNotIn("This can take", window.check_text.toPlainText())

    def test_check_without_a_model_says_so(self) -> None:
        window = launch()
        window.show_check()
        wait_for(lambda: "Could not check" in window.check_text.toPlainText())

    def test_evaluation(self) -> None:
        window = launch()
        window.run_evaluation()
        wait_for(lambda: window.tabs.currentIndex() == 2)
        self.assertIn("keyword", window.evaluation.toPlainText())

    def test_evaluation_without_a_benchmark_says_so(self) -> None:
        window = launch()
        (window.model.bible.folder / "benchmark.jsonl").unlink()
        window.run_evaluation()
        wait_for(lambda: window.tabs.currentIndex() == 2)
        self.assertNotIn("keyword", window.evaluation.toPlainText())

    def test_focus_search(self) -> None:
        window = launch()
        window.focus_search()
        window.search.setText("abc")
        window.focus_search()
        self.assertEqual(window.search.selectedText(), "abc")


class ViewTests(unittest.TestCase):
    def test_portrait(self) -> None:
        window = launch()
        window._show_portrait(png())
        self.assertFalse(window.portrait.pixmap().isNull())
        window._show_portrait(b"not an image")
        self.assertTrue(window.portrait.pixmap().isNull())
        window._show_portrait(None)
        self.assertTrue(window.portrait.pixmap().isNull())

    def test_marks_count_in_utf16_units(self) -> None:
        edit = make_text(editable=False)
        edit.setPlainText("🙂 Ada")
        mark(edit, [(3, 3)])
        selections = edit.extraSelections()
        self.assertEqual(selections[0].cursor.selectedText(), "Ada")

    def test_marking_nothing_clears_the_marks(self) -> None:
        edit = make_text(editable=False)
        edit.setPlainText("abc")
        mark(edit, [(0, 1)])
        mark(edit, [])
        self.assertEqual(edit.extraSelections(), [])


class ReaderTests(unittest.TestCase):
    def test_the_character_is_drawn_as_markdown_without_front_matter(self) -> None:
        window = launch()
        shown = window.reader.toPlainText()
        self.assertIn("Goal", shown)
        self.assertNotIn("##", shown)
        self.assertNotIn("demo-ada-vale", shown)
        self.assertIs(window.page.currentWidget(), window.reader)
        self.assertIn("<h2", window.reader.toHtml())

    def test_the_edit_button_switches_to_the_source(self) -> None:
        window = launch()
        window.edit_button.click()
        self.assertIs(window.page.currentWidget(), window.editor)
        window.edit_button.click()
        self.assertIs(window.page.currentWidget(), window.reader)

    def test_edits_show_in_the_reading_view(self) -> None:
        window = launch()
        window.editor.appendPlainText("## Habit\nHums while working.")
        self.assertIn("Hums while working.", window.reader.toPlainText())

    def test_search_matches_are_highlighted_in_the_reading_view(self) -> None:
        window = launch()
        window.search.setText("lighthouse")
        self.assertTrue(window.reader.extraSelections())

    def test_a_new_character_opens_for_editing(self) -> None:
        window = launch()
        with patch.object(window_module, "ask_text", return_value="Zed Quill"):
            window.new_character()
        self.assertIs(window.page.currentWidget(), window.editor)


class ClosedWindowTests(unittest.TestCase):
    def test_a_result_for_a_closed_window_is_dropped_quietly(self) -> None:
        from shiboken6 import delete

        delivery = worker_module._Delivery(lambda _result: None)
        task = worker_module._Task(lambda: 1, delivery)
        delete(delivery)
        task.run()


class ThemeTests(unittest.TestCase):
    def test_the_style_sheet_is_applied_and_names_real_widgets(self) -> None:
        app = QApplication.instance() or QApplication([])
        theme.apply(app)
        self.assertIn("QLabel#title", app.styleSheet())
        window = launch()
        self.assertEqual(window.name_label.objectName(), "title")
        self.assertEqual(window.save_button.objectName(), "primary")


class EmbedderNoteTests(unittest.TestCase):
    def test_the_toy_embedder_is_called_out(self) -> None:
        self.assertIn("--embedder mlx", embedder_note("hashing-256"))
        self.assertEqual(embedder_note("mlx-all-MiniLM"), "Embedder: mlx-all-MiniLM")

    def test_the_window_shows_it(self) -> None:
        window = launch()
        labels = [w.text() for w in window.statusBar().findChildren(QLabel)]
        self.assertTrue(any("Embedder: hashing" in text for text in labels))


class AppTests(unittest.TestCase):
    def test_run_shows_the_window_and_runs_the_loop(self) -> None:
        with patch.object(QApplication, "exec", return_value=7):
            self.assertEqual(app_module.run(make_model()), 7)
        APP.applicationStateChanged.emit(Qt.ApplicationState.ApplicationActive)
        APP.applicationStateChanged.emit(Qt.ApplicationState.ApplicationInactive)


class WorkerTests(unittest.TestCase):
    def test_result_arrives_on_the_gui_thread(self) -> None:
        results: list[object] = []
        run_in_background(lambda: 41 + 1, results.append)
        wait_for(lambda: results)
        self.assertEqual(results, [42])

    def test_an_exception_is_handed_over(self) -> None:
        results: list[object] = []

        def fail() -> int:
            raise ValueError("no")

        run_in_background(fail, results.append)
        wait_for(lambda: results)
        self.assertIsInstance(results[0], ValueError)


class DialogTests(unittest.TestCase):
    def test_confirm_returns_the_button_pressed(self) -> None:
        for label, expected in (("Save", "first"), ("Discard", "second"), ("Cancel", "cancel")):
            click_later(label)
            self.assertEqual(confirm(None, "Save?", "detail", "Save", "Discard"), expected)

    def test_ask_text(self) -> None:
        def type_and_accept() -> None:
            dialog = APP.activeModalWidget()
            dialog.setTextValue("  Zed  ")
            dialog.accept()

        QTimer.singleShot(50, type_and_accept)
        self.assertEqual(ask_text(None, "Name?", "Create"), "Zed")

    def test_ask_text_cancelled_or_empty(self) -> None:
        QTimer.singleShot(50, lambda: APP.activeModalWidget().reject())
        self.assertIsNone(ask_text(None, "Name?", "Create"))
        QTimer.singleShot(50, lambda: APP.activeModalWidget().accept())
        self.assertIsNone(ask_text(None, "Name?", "Create"))
