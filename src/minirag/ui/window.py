"""Build the main window and decide what every click, key and edit does."""

from typing import TYPE_CHECKING
from typing import override

from PySide6.QtCore import QByteArray
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtGui import QColor
from PySide6.QtGui import QFont
from PySide6.QtGui import QKeySequence
from PySide6.QtGui import QPixmap
from PySide6.QtGui import QTextCharFormat
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QDialog
from PySide6.QtWidgets import QHBoxLayout
from PySide6.QtWidgets import QLabel
from PySide6.QtWidgets import QLineEdit
from PySide6.QtWidgets import QListWidget
from PySide6.QtWidgets import QListWidgetItem
from PySide6.QtWidgets import QMainWindow
from PySide6.QtWidgets import QMenu
from PySide6.QtWidgets import QPlainTextEdit
from PySide6.QtWidgets import QProgressBar
from PySide6.QtWidgets import QPushButton
from PySide6.QtWidgets import QSizePolicy
from PySide6.QtWidgets import QSplitter
from PySide6.QtWidgets import QStackedWidget
from PySide6.QtWidgets import QTabWidget
from PySide6.QtWidgets import QTextBrowser
from PySide6.QtWidgets import QTextEdit
from PySide6.QtWidgets import QVBoxLayout
from PySide6.QtWidgets import QWidget

from minirag.appmodel import ConflictError
from minirag.appmodel import body_markdown
from minirag.appmodel import describe_answer
from minirag.appmodel import describe_evaluation
from minirag.appmodel import describe_issues
from minirag.appmodel import highlighted_lines
from minirag.ui.dialogs import ask_text
from minirag.ui.dialogs import confirm
from minirag.ui.mapview import MapView
from minirag.ui.worker import run_in_background

if TYPE_CHECKING:
    from PySide6.QtGui import QCloseEvent

    from minirag.appmodel import AppModel
    from minirag.appmodel import CharacterView
    from minirag.appmodel import SearchResult
    from minirag.consistency import Issue
    from minirag.metrics import Report
    from minirag.rag import Answer

READER_CSS = "h1 { font-size: 24px; } h2 { font-size: 17px; margin-top: 18px; } p { line-height: 140%; }"
PLACEHOLDERS = {"search": "Search characters", "ask": "Ask about the cast"}
TAB_CHARACTER, TAB_ANSWER, TAB_EVALUATION = 0, 1, 2
PEN = QColor(255, 226, 90, 150)


def embedder_note(name: str) -> str:
    """Say which embedder the window searches with, and warn about the one that only matches shared words.

    >>> embedder_note("mlx-all-MiniLM-L6-v2-4bit")
    'Embedder: mlx-all-MiniLM-L6-v2-4bit'
    >>> embedder_note("hashing-256")
    'Embedder: hashing-256 (matches shared words only: start with --embedder mlx for meaning)'

    :param name: the embedder's name.
    :return: the text for the status bar.
    """
    note = f"Embedder: {name}"
    return (
        f"{note} (matches shared words only: start with --embedder mlx for meaning)"
        if name.startswith("hashing")
        else note
    )


def make_text(*, editable: bool) -> QPlainTextEdit:
    """Make a monospaced text area.

    :param editable: whether the user may type in it.
    :return: the widget.
    """
    edit = QPlainTextEdit()
    edit.setReadOnly(not editable)
    font = QFont("Menlo")
    font.setStyleHint(QFont.StyleHint.Monospace)
    edit.setFont(font)
    return edit


def mark(edit: QPlainTextEdit, ranges: list[tuple[int, int]]) -> None:
    """Paint ranges of a text area with a highlighter-pen background, without changing its text.

    :param edit: the text area.
    :param ranges: ``(start, length)`` in UTF-16 units, as :func:`~minirag.appmodel.highlight_ranges` gives them,
        which is how Qt counts positions too.
    """
    selections: list[QTextEdit.ExtraSelection] = []
    for start, length in ranges:
        selection = QTextEdit.ExtraSelection()
        cursor = QTextCursor(edit.document())
        cursor.setPosition(start)
        cursor.setPosition(start + length, QTextCursor.MoveMode.KeepAnchor)
        selection.cursor = cursor  # type: ignore[attr-defined]
        selection.format = QTextCharFormat()  # type: ignore[attr-defined]
        selection.format.setBackground(PEN)  # type: ignore[attr-defined]
        selections.append(selection)
    edit.setExtraSelections(selections)
    if ranges:
        cursor = QTextCursor(edit.document())
        cursor.setPosition(ranges[0][0])
        edit.setTextCursor(cursor)
        edit.centerCursor()


def mark_lines(view: QTextBrowser, lines: list[str]) -> None:
    """Highlight each line wherever it occurs in a rendered view, and scroll to the first.

    :param view: the rendered text.
    :param lines: the lines to look for, as plain text.
    """
    selections: list[QTextEdit.ExtraSelection] = []
    for line in lines:
        cursor = view.document().find(line)
        if cursor.isNull():
            continue
        selection = QTextEdit.ExtraSelection()
        selection.cursor = cursor  # type: ignore[attr-defined]
        selection.format = QTextCharFormat()  # type: ignore[attr-defined]
        selection.format.setBackground(PEN)  # type: ignore[attr-defined]
        selections.append(selection)
    view.setExtraSelections(selections)
    if selections:
        caret = QTextCursor(view.document())
        caret.setPosition(selections[0].cursor.selectionStart())  # type: ignore[attr-defined]
        view.setTextCursor(caret)
        view.ensureCursorVisible()


class MainWindow(QMainWindow):
    """Own the views and the state the user is looking at.

    :param model: what the window can do.
    """

    def __init__(self, model: AppModel) -> None:
        super().__init__()
        self.model = model
        self.result: SearchResult | None = None
        self.current: CharacterView | None = None
        self.rows = model.listing()
        self.matched: set[str] = set()
        self.dialog: QDialog | None = None
        self.setWindowTitle("Character Bible")
        self.resize(1120, 740)
        self._build_toolbar()
        self._build_body()
        self._build_menu()
        self.fill_list()
        if self.rows:
            self.select(self.rows[0][0])

    # --- what the user does -------------------------------------------------------------------------------------

    def selection_changed(self, row: int) -> None:
        """Open the character the user clicked in the sidebar."""
        if 0 <= row < len(self.rows):
            self.open(self.rows[row][0])

    def search_typed(self, text: str) -> None:
        """Search as the user types; questions wait for Enter."""
        if self.mode == "search":
            self.run_search(text)

    def search_entered(self) -> None:
        """Run what the user typed when they pressed Enter, as a search or a question."""
        text = self.search.text()
        if self.mode == "ask":
            self.ask(text.strip())
        else:
            self.run_search(text)

    @property
    def mode(self) -> str:
        """Tell what the search field does: it asks while the Answer tab is showing, and searches otherwise."""
        return "ask" if self.tabs.currentIndex() == TAB_ANSWER else "search"

    def tab_changed(self) -> None:
        """Show what the search field will do now."""
        self.search.setPlaceholderText(PLACEHOLDERS[self.mode])

    def set_editing(self, *, editing: bool) -> None:
        """Show the character as editable Markdown source, or drawn as Markdown."""
        self.page.setCurrentWidget(self.editor if editing else self.reader)

    def draw_markdown(self) -> None:
        """Draw the character's Markdown, without its front matter, in the reading view."""
        self.reader.setMarkdown(body_markdown(self.editor.toPlainText()))

    def focus_search(self) -> None:
        """Put the cursor in the search field."""
        self.search.setFocus()
        self.search.selectAll()

    def new_character(self) -> None:
        """Ask for a name and start a new character file."""
        name = ask_text(self, "New character", "Create")
        if name and self.leave():
            path = self.model.create(name)
            self.rows = self.model.listing()
            self.fill_list()
            self.select(path)
            self.edit_button.setChecked(True)
            self.editor.setFocus()

    def run_search(self, text: str) -> None:
        """Find the characters that match, mark them in the sidebar and open the best one."""
        query = text.strip()
        self.result = self.model.search(query) if query else None
        self.matched = set(self.result.paths) if self.result else set()
        self.fill_list()
        self.statusBar().showMessage(f"{len(self.matched)} characters match." if query else "")
        if self.result and self.result.paths:
            self.select(self.result.paths[0])

    def ask(self, question: str) -> None:
        """Answer a question with the local model, off the GUI thread."""
        if not question:
            return
        self.statusBar().showMessage("Asking the local model...")
        self.answer.setPlainText("Thinking...")
        self.tabs.setCurrentIndex(TAB_ANSWER)
        run_in_background(lambda: self.model.ask(question), self._answered)

    def select(self, path: str) -> None:
        """Select a character in the sidebar and open it."""
        self._select_row(path)
        self.open(path)

    def open(self, path: str) -> None:
        """Show a character's file, with the parts a search matched highlighted."""
        if not self.leave():
            if self.current is not None:
                self._select_row(self.current.path)
            return
        view = self.model.open(path, self.result.hits if self.result else ())
        self.current = view
        self.editor.setPlainText(view.text)
        self.editor.document().setModified(False)
        mark(self.editor, list(view.highlights))
        mark_lines(self.reader, highlighted_lines(view.text, view.highlights))
        self.name_label.setText(view.name)
        self._show_portrait(view.portrait)
        self.similar_button.setEnabled(True)
        self.tabs.setCurrentIndex(TAB_CHARACTER)

    def leave(self) -> bool:
        """Settle unsaved edits before the window shows something else or closes.

        :return: ``True`` if it is fine to go on, ``False`` if the user cancelled.
        """
        if not self.editor.document().isModified() or self.current is None:
            return True
        choice = confirm(
            self, f"Save changes to {self.current.name}?", "Your edits are lost if you discard them.", "Save", "Discard"
        )
        return self.save() if choice == "first" else choice == "second"

    def save(self) -> bool:
        """Save the character's file, asking what to do if it changed on disk meanwhile.

        :return: ``True`` if the file was saved.
        """
        view = self.current
        if view is None:
            return False
        text = self.editor.toPlainText()
        try:
            problems = self.model.save(view.path, text)
        except ConflictError:
            return self._resolve_conflict(view, text)
        self._saved(view, problems)
        return True

    def show_map(self) -> None:
        """Open the cast map in a dialog; clicking a dot opens that character."""
        view = MapView(self.model.cast_map())
        view.selected.connect(self._map_selected)
        self._open_dialog("Cast map", view)

    def show_check(self) -> None:
        """Open the consistency check in a dialog, and run it off the GUI thread."""
        self.check_text = make_text(editable=False)
        self.check_text.setPlainText(
            "Checking every character, and every pair that looks related, with the local model.\n\nThis can take a few minutes."
        )
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.addWidget(self.check_text)
        layout.addWidget(self.busy)
        self._open_dialog("Consistency check", box)
        run_in_background(self.model.check, self._checked)

    def run_evaluation(self) -> None:
        """Measure the retrieval modes on the vault's golden set, off the GUI thread."""
        self.statusBar().showMessage("Measuring...")
        self.evaluation.setPlainText("Measuring retrieval on benchmark.jsonl...")
        run_in_background(self.model.evaluate, self._evaluated)

    def refresh_from_disk(self) -> None:
        """Pick up edits made outside the app; called whenever the app becomes active."""
        report = self.model.sync()
        if report.unchanged:
            return
        self.rows = self.model.listing()
        self.fill_list()
        current = self.current
        if current is not None and current.path in report.changed + report.removed:
            self._current_changed(current, removed=current.path in report.removed)
        elif current is not None:
            self._select_row(current.path)

    def fill_list(self) -> None:
        """Fill the sidebar; a character the search matched is bold on a highlighter-pen background."""
        self.sidebar.blockSignals(True)  # noqa: FBT003
        self.sidebar.clear()
        for path, name in self.rows:
            item = QListWidgetItem(name)
            if path in self.matched:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
                item.setBackground(PEN)
                item.setForeground(QColor("#2b2b2b"))
            self.sidebar.addItem(item)
        self.sidebar.blockSignals(False)  # noqa: FBT003
        if self.current is not None:
            self._select_row(self.current.path)

    def fill_similar(self) -> None:
        """Fill the menu of the Similar button with the characters most like the open one."""
        self.similar_menu.clear()
        if self.current is None:
            return
        for other in self.model.similar(self.current.path):
            action = self.similar_menu.addAction(f"{other.name}\t{other.score:.2f}")
            action.triggered.connect(lambda _checked=False, path=other.path: self.select(path))

    @override
    def closeEvent(self, event: QCloseEvent) -> None:
        """Offer to save unsaved edits before closing."""
        if self.leave():
            event.accept()
        else:
            event.ignore()

    # --- building the views -------------------------------------------------------------------------------------

    def _build_toolbar(self) -> None:
        bar = self.addToolBar("Main")
        bar.setMovable(False)
        for title, shortcut, slot in (
            ("New", "Ctrl+N", self.new_character),
            ("Cast map", "", self.show_map),
            ("Check", "", self.show_check),
        ):
            action = QAction(title, self)
            action.setShortcut(QKeySequence(shortcut))
            action.triggered.connect(slot)
            bar.addAction(action)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar.addWidget(spacer)
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText(PLACEHOLDERS["search"])
        self.search.setFixedWidth(280)
        self.search.textChanged.connect(self.search_typed)
        self.search.returnPressed.connect(self.search_entered)
        bar.addWidget(self.search)

    def _build_body(self) -> None:
        self.sidebar = QListWidget()
        self.sidebar.setMinimumWidth(200)
        self.sidebar.currentRowChanged.connect(self.selection_changed)
        split = QSplitter()
        split.setHandleWidth(1)
        split.addWidget(self.sidebar)
        split.addWidget(self._build_detail())
        split.setStretchFactor(1, 1)
        self.setCentralWidget(split)
        self.statusBar().addPermanentWidget(QLabel(embedder_note(self.model.bible.embedder.name)))

    def _build_detail(self) -> QWidget:
        detail = QWidget()
        layout = QVBoxLayout(detail)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(14)
        top = QHBoxLayout()
        top.setSpacing(10)
        self.portrait = QLabel()
        self.portrait.setFixedSize(40, 40)
        self.name_label = QLabel()
        self.name_label.setObjectName("title")
        self.similar_button = QPushButton("Similar characters")
        self.similar_button.setEnabled(False)
        self.similar_menu = QMenu(self.similar_button)
        self.similar_menu.aboutToShow.connect(self.fill_similar)
        self.similar_button.setMenu(self.similar_menu)
        self.edit_button = QPushButton("Edit")
        self.edit_button.setCheckable(True)
        self.edit_button.toggled.connect(lambda checked=False: self.set_editing(editing=checked))
        self.save_button = QPushButton("Save")
        self.save_button.setObjectName("primary")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save)
        for widget in (self.portrait, self.name_label):
            top.addWidget(widget)
        top.addStretch()
        top.addWidget(self.similar_button)
        top.addWidget(self.edit_button)
        top.addWidget(self.save_button)
        layout.addLayout(top)
        self.tabs = QTabWidget()
        self._add_tabs()
        self.tabs.currentChanged.connect(self.tab_changed)
        layout.addWidget(self.tabs)
        return detail

    def _add_tabs(self) -> None:
        self.editor = make_text(editable=True)
        self.editor.document().modificationChanged.connect(self.save_button.setEnabled)
        self.editor.textChanged.connect(self.draw_markdown)
        self.reader = QTextBrowser()
        self.reader.setOpenExternalLinks(True)
        self.reader.document().setDefaultStyleSheet(READER_CSS)
        self.reader.document().setDocumentMargin(10)
        self.page = QStackedWidget()
        self.page.addWidget(self.reader)
        self.page.addWidget(self.editor)
        self.tabs.addTab(self.page, "Character")
        self.answer = QTextBrowser()
        self.answer.setPlainText("Type a question in the field above and press Enter.")
        self.tabs.addTab(self.answer, "Answer")
        page = QWidget()
        layout = QVBoxLayout(page)
        button = QPushButton("Run evaluation")
        button.clicked.connect(self.run_evaluation)
        self.evaluation = QTextBrowser()
        self.evaluation.setPlainText("Compares keyword, semantic and hybrid search on the vault's benchmark.jsonl.")
        row = QHBoxLayout()
        row.addWidget(button)
        row.addStretch()
        layout.addLayout(row)
        layout.addWidget(self.evaluation)
        self.tabs.addTab(page, "Evaluation")

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        for title, shortcut, slot in (
            ("&New character", "Ctrl+N", self.new_character),
            ("&Save", "Ctrl+S", self.save),
            ("&Quit", "Ctrl+Q", self.close),
        ):
            action = file_menu.addAction(title)
            action.setShortcut(QKeySequence(shortcut))
            action.triggered.connect(slot)
        find = self.menuBar().addMenu("&Edit").addAction("&Search")
        find.setShortcut(QKeySequence("Ctrl+F"))
        find.triggered.connect(self.focus_search)

    # --- helpers ------------------------------------------------------------------------------------------------

    def _show_portrait(self, data: bytes | None) -> None:
        pixmap = QPixmap()
        if data and pixmap.loadFromData(QByteArray(data)):
            self.portrait.setPixmap(
                pixmap.scaled(40, 40, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            )
            self.portrait.show()
        else:
            self.portrait.clear()
            self.portrait.hide()

    def _select_row(self, path: str) -> None:
        paths = [p for p, _ in self.rows]
        if path in paths:
            self.sidebar.blockSignals(True)  # noqa: FBT003
            self.sidebar.setCurrentRow(paths.index(path))
            self.sidebar.blockSignals(False)  # noqa: FBT003

    def _saved(self, view: CharacterView, problems: tuple[str, ...]) -> None:
        self.editor.document().setModified(False)
        self.rows = self.model.listing()
        self.fill_list()
        self._select_row(view.path)
        self.name_label.setText(self.model.bible.names.get(view.path, view.name))
        note = f" Could not read cleanly: {'; '.join(problems)}" if problems else ""
        self.statusBar().showMessage(f"Saved.{note}")

    def _resolve_conflict(self, view: CharacterView, text: str) -> bool:
        choice = confirm(
            self,
            f"{view.name} changed on disk",
            "Another program edited this file after it was opened here. Saving would overwrite that change.",
            "Keep my version",
            "Load the file on disk",
        )
        if choice == "first":
            self._saved(view, self.model.save(view.path, text, overwrite=True))
            return True
        if choice == "second":
            self.model.sync()
            self.editor.document().setModified(False)
            self.open(view.path)
        return False

    def _current_changed(self, view: CharacterView, *, removed: bool) -> None:
        if removed:
            self.current = None
            self.editor.setPlainText("")
            self.editor.document().setModified(False)
            self.name_label.setText("")
            self.statusBar().showMessage(f"{view.name} was deleted outside the app.")
        elif self.editor.document().isModified():
            self.statusBar().showMessage(f"{view.name} changed on disk; saving will ask what to do.")
        else:
            self.open(view.path)
            self.statusBar().showMessage(f"{view.name} was changed outside the app and has been reloaded.")

    def _answered(self, outcome: Answer | Exception) -> None:
        if isinstance(outcome, Exception):
            self.answer.setPlainText(f"Could not answer: {outcome}")
            self.statusBar().showMessage("The question failed.")
            return
        self.answer.setMarkdown(describe_answer(outcome, markdown=True))
        by_name = {name: path for path, name in self.rows}
        cited = {by_name.get(passage.title.split(" · ")[0]) for passage in outcome.cited_passages}
        self.matched = {path for path in cited if path}
        self.fill_list()
        self.statusBar().showMessage("Answered.")

    def _checked(self, outcome: list[Issue] | Exception) -> None:
        self.busy.hide()
        names = dict(self.rows)
        text = f"Could not check: {outcome}" if isinstance(outcome, Exception) else describe_issues(outcome, names)
        self.check_text.setPlainText(text)

    def _evaluated(self, outcome: dict[str, Report] | Exception) -> None:
        if isinstance(outcome, Exception):
            self.evaluation.setPlainText(str(outcome))
        else:
            self.evaluation.setMarkdown(describe_evaluation(outcome))
        self.statusBar().showMessage("")
        self.tabs.setCurrentIndex(TAB_EVALUATION)

    def _map_selected(self, path: str) -> None:
        if self.dialog is not None:
            self.dialog.close()
        self.select(path)

    def _open_dialog(self, title: str, content: QWidget) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        layout = QVBoxLayout(dialog)
        layout.addWidget(content)
        close = QPushButton("Close")
        close.clicked.connect(dialog.close)
        layout.addWidget(close, alignment=Qt.AlignmentFlag.AlignRight)
        dialog.resize(720, 520)
        self.dialog = dialog
        dialog.open()
