[🏠 Contents](index.md) · [← Previous: Chapter 14 — The Character Bible](14-the-character-bible.md)

# Chapter 15 — The Desktop App

The Character Bible has had a command line since Chapter 14. This chapter puts a window on it: a desktop app in PySide6 (Qt), started with `uv run minirag app ./cast`. It runs wherever Qt does: macOS, Linux and Windows. The interesting part is not the widgets. It is how little of the app the widgets are allowed to decide.

## 15.1 What it does

![The window after searching for "lighthouse": matching characters are bold and highlighted in the list, and the matching passages in the open character.](images/desktop-app.png)

*The window, rendered offscreen on Linux by the same code the tests drive.*

* A **toolbar** with the **New**, **Cast map** and **Check** buttons, and the search field at the right. The field follows the tab: on **Character** or **Evaluation** the list reacts as you type; on **Answer**, Enter sends the question to the local model.
* A **character list** on the left. Characters that match the search are bold on a highlighter-pen background.
* The **selected character** on the right, as editable Markdown, with the parts that matched highlighted. Above it: the portrait (an image stored as a blob, Chapter 3), a **Save** button and a **Similar characters** button that drops down the five nearest characters.
* A **cast map** dialog showing the map of Chapter 7; click a dot to open that character.
* A **consistency check** dialog: inside each character and between related ones, with a busy bar while the model works.
* Three tabs: **Character** (the file drawn as Markdown, with an **Edit** button that shows the source to type in; the editor stays the one place that holds the text, and the drawn view is rebuilt from it whenever it changes), **Answer** (the answer drawn as Markdown, then its numbered sources, then the passages that were retrieved but not cited) and **Evaluation** (the benchmark of Chapter 5 on the vault's `benchmark.jsonl`, as a table with one column per search mode and the best score of each row in bold).
* **Save** with the conflict rule of [§13.3](13-the-vault.md), **New** (a character from a name), a question before closing with unsaved edits, and edits made in other programs picked up whenever the app becomes active again.

## 15.2 Two layers

```mermaid
flowchart LR
    subgraph ui["minirag.ui (Qt)"]
        W[MainWindow] --> V[MapView, dialogs, worker]
    end
    W --> M[AppModel]
    subgraph core["minirag (no Qt)"]
        M --> B[CharacterBible]
    end
```

`minirag.appmodel` has no Qt import. It decides everything the window shows: the list of characters, which passages to highlight, whether a save would overwrite someone else's edit, what a consistency report says in words. `minirag.ui` only draws those answers and forwards clicks. That keeps the part that can be wrong in subtle ways, the rules, free of the part that is hard to drive, the widgets. Both have tests (`tests/test_app.py`, `tests/test_ui.py`), and the UI tests drive the *real* widgets, offscreen, so no screen is needed.

## 15.3 The model

```python
# src/minirag/appmodel.py (ConflictError)
class ConflictError(Exception):
    """Say that a file changed on disk after the app read it, so saving would overwrite someone's work."""
```

A search result becomes highlights. The text of each retrieved chunk is looked for in the file, tolerant of line breaks and extra spaces, and the answer is given in **UTF-16 units**, because that is how Qt counts positions in a text document. A Python index would be wrong for any text containing an emoji or a character outside the basic plane.

```python
# src/minirag/appmodel.py (highlight_ranges)
def highlight_ranges(text: str, snippets: Iterable[str]) -> tuple[tuple[int, int], ...]:
    r"""Find where each snippet occurs in a text, ignoring differences in white space.

    Chunks are made of whole sentences joined by single spaces, while the file may break lines anywhere; the
    ranges are ``(start, length)`` in UTF-16 units, because that is how Qt counts characters.

    >>> highlight_ranges("Ada keeps\nthe light. She waits.", ["Ada keeps the light."])
    ((0, 20),)
    >>> highlight_ranges("😀 Ada", ["Ada"])
    ((3, 3),)

    :param text: the text to search.
    :param snippets: the texts to look for.
    :return: the ranges, in order, without duplicates.
    """
    found: set[tuple[int, int]] = set()
    for snippet in snippets:
        words = snippet.split()
        if words:
            pattern = re.compile(r"\s+".join(re.escape(word) for word in words))
            found.update(_span(text, match) for match in pattern.finditer(text))
    return tuple(sorted(found))
```

Here is the conflict rule at work. The model records a digest of the file when it opens it. If the file on disk has a different digest when the user saves, the model refuses:

```pycon
>>> import tempfile
>>> from pathlib import Path
>>> from minirag.appmodel import AppModel, ConflictError
>>> from minirag.bible import CharacterBible
>>> from minirag.demo import write_demo
>>> from minirag.embedders import HashingEmbedder
>>> folder = Path(tempfile.mkdtemp())
>>> _ = write_demo(folder)
>>> bible = CharacterBible(folder, HashingEmbedder(), state_dir=Path(tempfile.mkdtemp()))
>>> model = AppModel(bible)
>>> _ = model.sync()
>>> result = model.search("lighthouse")
>>> view = model.open(result.paths[0], result.hits)
>>> view.name, bool(view.highlights)
('Ada Vale', True)
>>> _ = (folder / view.path).write_text(view.text + "\n## Elsewhere\nEdited in another program.\n")
>>> try:
...     model.save(view.path, view.text + "\n## Habit\nHums while working.\n")
... except ConflictError:
...     print("refused: the file changed on disk")
refused: the file changed on disk
>>> model.save(view.path, view.text + "\n## Habit\nHums while working.\n", overwrite=True)
()
```

The window turns the refusal into a dialog with two buttons, *Keep my version* (call again with `overwrite=True`) and *Load the file on disk* (re-sync, drop the edits and open it again). Saving is atomic: the text goes to a temporary file in the same folder, which then replaces the original, so a crash never leaves half a file.

## 15.4 The map, without a plotting library

The map view draws its own dots. The only arithmetic is fitting the map's coordinates, which can be on any scale, into the widget with a margin:

```python
# src/minirag/appmodel.py (scale_points)
def scale_points(
    points: Sequence[tuple[float, float]], width: float, height: float, margin: float = 48.0
) -> list[tuple[float, float]]:
    """Fit map points into a drawing area, keeping the margin free and the proportions of the two axes independent.

    >>> scale_points([(0.0, 0.0), (1.0, 2.0)], 100, 100, margin=10)
    [(10.0, 10.0), (90.0, 90.0)]
    >>> scale_points([(5.0, 5.0)], 100, 50, margin=10)
    [(50.0, 25.0)]

    :param points: the map points; any scale.
    :param width: the drawing area's width.
    :param height: the drawing area's height.
    :param margin: the space to leave free on every side.
    :return: one ``(x, y)`` per point, inside the area; a lone coordinate, or points that agree on one axis, sit at the middle.
    """
    return [
        (_fit(x, [p[0] for p in points], width, margin), _fit(y, [p[1] for p in points], height, margin))
        for x, y in points
    ]
```

It lives in the model because it is plain maths and can be tested; the widget just calls it from `paintEvent` and again from `mousePressEvent`, so what is drawn and what can be clicked never disagree:

```python
# src/minirag/ui/mapview.py (MapView)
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
```

## 15.5 The Qt layer

Qt objects talk through *signals* and *slots*: a button emits `clicked`, and whatever was connected to it runs. `MainWindow` connects a handful of them (the search field's `textChanged` and `returnPressed`, the list's `currentRowChanged`, the document's `modificationChanged`) to ordinary methods, and everything else is calling those methods.

Two details are worth reading. First, whether the character has unsaved edits is not a flag we keep: it is `editor.document().isModified()`, which Qt maintains, and `setPlainText` followed by `setModified(False)` is how a freshly opened file starts clean. Second, highlighting must not change the text, so it uses *extra selections*, which paint a background over a range and leave the document alone:

```python
# src/minirag/ui/window.py (mark)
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
```

A local model can take minutes to answer. The GUI thread must not wait for it, or the window freezes. The rule is one function: run the work on a pool thread, and hand the result back on the GUI thread, the only one allowed to touch widgets. The hand-back is a *queued* signal, which Qt delivers on the thread the receiver lives in:

```python
# src/minirag/ui/worker.py (run_in_background)
def run_in_background[T](work: Callable[[], T], done: Callable[[T | Exception], None]) -> None:
    """Call ``work`` on a worker thread, then call ``done`` with its result on the GUI thread.

    An exception raised by ``work`` is passed to ``done`` as the result instead of being lost.

    :param work: the slow function.
    :param done: receives the result, or the exception; always runs on the GUI thread, where it may touch widgets.
    """
    delivery = _Delivery(cast("Callable[[object], None]", done))
    _ACTIVE.add(delivery)
    QThreadPool.globalInstance().start(_Task(work, delivery))
```

One Qt detail to know when saving: `toPlainText()` turns a non-breaking space into an ordinary one, so a character file that contains U+00A0 will have it replaced once it is saved from the window.

## 15.6 Installing and starting

The app is part of the one package, and PySide6 is a regular dependency (the `Essentials` distribution, which has the widgets and is much smaller than the full one):

```text
pip install minirag-book
minirag app ./cast
minirag app ./cast --embedder mlx --llm-model mlx-community/gemma-4-26b-a4b-it-4bit
```

MLX is installed in the variant that fits the machine, which `pyproject.toml` expresses with platform markers: on Apple Silicon, `mlx` brings its own Metal backend; on Linux, the CPU build (`mlx-lm[cpu]`) is requested, and an NVIDIA machine can install `mlx[cuda12]` or `mlx[cuda13]` by hand (not tried here alongside the CPU build); on other machines (an Intel Mac, Windows) MLX is skipped, and the hashing embedder or any OpenAI-compatible server (`llama.cpp`, Ollama, LM Studio) takes its place.

## 15.7 What was verified

The window is tested: more than forty tests open the real `MainWindow` with Qt's *offscreen* platform and drive it as a user would: typing in the search field, clicking the sidebar, editing and saving, answering the conflict dialogs, clicking dots on the map, running the model calls on the worker thread. That covers the logic, the wiring and the rendering paths. The look comes from one style sheet, `ui/theme.py`, on top of Qt's Fusion style, so the window looks the same everywhere and takes its colours from the system palette (the screenshot above was drawn on Linux). The tests do not cover how it *looks* on a given operating system, and it was run on Linux only: expect small differences on macOS and Windows (fonts, spacing, native dialogs). Report what you see with a screenshot; the logic they touch is in the tested layer.

## Questions and exercises

1. Why does `highlight_ranges` return UTF-16 units rather than Python string indexes? Give a string for which the two differ.
2. `run_in_background` hands the result back with a queued signal. What would go wrong if the worker thread called `done` directly?
3. In §15.3 the model refuses to save after the file changed. Name one situation where the digest changes but the content does not matter, and say what the user sees.
4. *Extend it:* add a **Delete** command to the model (`AppModel.delete(path)`), with a test, that removes the file and the index entry. Do not touch `ui/`.
5. *Extend it:* make the cast map colour use the character's role instead of the cluster, as a pure function that can be tested.
6. *Design:* the Check dialog runs for minutes. Sketch how to let the user cancel it, and what the model needs to support that.

Answers: [Appendix C, Chapter 15](appendix-c-answers.md#chapter-15).

---

[🏠 Contents](index.md) · [Next: Appendix A — Setup →](appendix-a-setup.md)
