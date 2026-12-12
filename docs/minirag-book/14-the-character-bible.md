[🏠 Contents](index.md) · [← Previous: Chapter 13 — The Vault](13-the-vault.md)

# Chapter 14 — The Character Bible

Everything meets here. `CharacterBible` takes a folder of character files and an embedder, keeps a minidb index over them, and offers the operations of the earlier chapters as methods: `search`, `similar`, `duplicates`, `cast_map`, `ask`. A small command line, `minirag`, exposes them. Last, a pointer to the desktop app of [Chapter 15](15-the-desktop-app.md).

## 14.1 The schema

Two tables, and the foreign key that ties them:

| Table | Columns | Notes |
|---|---|---|
| `characters` | `path` (primary key), `name`, `role`, `hash`, `portrait` (`Blob`) | one row per file; the first image becomes the portrait |
| `chunks` | `path` (→ `characters`, **cascade**), `section`, `position`, `text`, `vec` (`VectorType`) | one row per chunk; a vector index on `vec`, a hash index on `path` |

Deleting a character's row deletes its chunks, by the foreign key's `on_delete="cascade"`, in the same transaction. The lexical (BM25) index and the map from path to name are *derived* from the tables and rebuilt when the bible is opened.

## 14.2 Sync

`sync` is the one operation that touches both the folder and the database. It compares the *content hash* of each file with the stored one:

* a file whose path is not known is **added**;
* a known path with a different hash is **changed**, and its old chunks are dropped and rebuilt;
* a stored path with no file is **removed**;
* a file that cannot be read cleanly is still indexed with what could be read, and the trouble is listed under **problems**.

```python
# src/minirag/bible.py (SyncReport)
@dataclass
class SyncReport:
    """Hold what a sync did.

    :param added: files indexed for the first time.
    :param changed: files re-indexed because their content changed.
    :param removed: files dropped from the index because they are gone.
    :param problems: per file, the things the reader had to ignore.
    """

    added: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    problems: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def unchanged(self) -> bool:
        """Tell whether the sync found nothing to do.

        :return: ``True`` if nothing was added, changed or removed.
        """
        return not (self.added or self.changed or self.removed)
```

```pycon
>>> import tempfile
>>> from pathlib import Path
>>> from minirag.bible import CharacterBible
>>> from minirag.demo import write_demo
>>> from minirag.embedders import HashingEmbedder
>>> folder = Path(tempfile.mkdtemp())
>>> _ = write_demo(folder)
>>> state = Path(tempfile.mkdtemp())
>>> bible = CharacterBible(folder, HashingEmbedder(), state_dir=state)
>>> report = bible.sync()
>>> len(report.added), report.unchanged
(8, False)
>>> bible.sync().unchanged
True
```

The second sync found nothing to do: that is what makes opening a large vault cheap. Now edit one file by hand, break another, delete a third:

```pycon
>>> ada = folder / "ada-vale.md"
>>> _ = ada.write_text(ada.read_text() + "\n## Secret\nShe once left the island for a night.\n")
>>> (folder / "marek-holt.md").write_text("---\nname: Marek\nbroken line\n---\n\n## Fear\nPrison.\n")
49
>>> (folder / "ines-calloway.md").unlink()
>>> report = bible.sync()
>>> report.changed, report.removed
(['ada-vale.md', 'marek-holt.md'], ['ines-calloway.md'])
>>> report.problems
{'marek-holt.md': ("front matter line 2 ignored: 'broken line'",)}
```

All three changes were picked up: `ada-vale.md` was re-indexed, `ines-calloway.md` was dropped, and `marek-holt.md` was re-indexed with its broken line ignored and reported. Nothing raised.

## 14.3 Persistence

`state_dir` makes the index survive restarts. It uses minidb's storage (a snapshot plus a write-ahead log) in a sub-folder named after the embedder, so that vectors from different models can never be mixed. Because the *folder* is the truth, losing the state folder only costs a re-sync. The command line and the app keep it in `.minirag` inside the cast folder by default (`--state` moves it, `--no-state` keeps nothing), so only the files that changed are embedded again on the next start. A folder whose name starts with a dot is never read as characters.

```pycon
>>> again = CharacterBible(folder, HashingEmbedder(), state_dir=state)
>>> again.sync().unchanged
True
>>> len(again.db.select("chunks")) == len(bible.db.select("chunks"))
True
```

A restart found the index as it was and the sync had nothing to do.

## 14.4 Using it

```pycon
>>> [h.name for h in again.search("who feels guilty about a drowned sibling?", k=3)]
['Ada Vale', 'Old Bram', 'Old Bram']
>>> [s.name for s in again.similar("ada-vale.md", k=2)]
['Old Bram', 'Lysa Brandt']
>>> [p.name for p in again.cast_map(groups=2)][:3]
['Father Anselm', 'Lysa Brandt', 'Captain Noor Farouk']
```

(For this paraphrase the word-based stand-in embedder does not put Ada in the top three: the gap a real model closes, and the reason for Chapter 5.) `ask` needs a language model; with none configured it says so:

```pycon
>>> try:
...     again.ask("Who keeps the lighthouse?")
... except RuntimeError as error:
...     print(error)
no language model: pass llm= to CharacterBible
```

With a model, from the command line (after `mlx_lm.server`, Chapter 9):

```text
$ uv run minirag demo ./cast
$ uv run minirag search ./cast "who is afraid of the sea?" --mode hybrid
$ uv run minirag similar ./cast ada.md
$ uv run minirag ask ./cast "Who keeps the lighthouse?" --embedder mlx
$ uv run minirag eval ./cast
$ uv run minirag check ./cast          # contradictions, with the local LLM
$ uv run minirag finetune ./cast       # data and command for Chapter 12
```

## 14.5 Consistency checks

The author's third problem was contradictions: "Ada lives alone" in one file, "Marek visits Ada on Sundays" in another. The module `consistency.py` does two passes with the local model: *within* a character (ask the model to list statements that contradict each other), and *between* characters that look related (pairs chosen by name mentions, so that the number of model calls grows with the cast, not with the cast squared). The demo cast has two contradictions planted on purpose. The model's verdicts are suggestions for the author, not facts: the module returns `Issue` objects with the two passages quoted, and a person decides. Two filters keep the list honest: an issue found in a *pair* must quote both characters (one that quotes only one is a self-contradiction, which the first pass reports), and issues that quote the same words are reported once. The prompt also says that an arc or a goal describes change, so "she learns to leave the island" is not a contradiction with "she never leaves the island".

```python
# src/minirag/consistency.py (related_pairs)
def related_pairs(bible: CharacterBible) -> list[tuple[str, str]]:
    """Find the pairs of characters where one's file mentions the other by name.

    Checking every pair would grow with the square of the cast; characters who never mention each
    other rarely contradict each other, so a name mention is a cheap filter.

    :param bible: the cast.
    :return: each related pair once, in file order.
    """
    texts = {path: bible.character(path).text for path in bible.names}
    pairs: list[tuple[str, str]] = []
    paths = list(texts)
    for i, a in enumerate(paths):
        for b in paths[i + 1 :]:
            if _mentions(texts[a], bible.names[b]) or _mentions(texts[b], bible.names[a]):
                pairs.append((a, b))  # noqa: PERF401 - the condition spans two directions
    return pairs
```

## 14.6 What is not here

The desktop app is [Chapter 15](15-the-desktop-app.md). Left out, on purpose:

1. Following renames by `id` (0.3.0 re-indexes a renamed file as a new one).
2. A numpy backend behind `vectors.py`, although §6.4 measures what it would buy.
3. Image embeddings: portraits are stored and shown, not searched.

## Questions and exercises

1. `CharacterBible` keeps its state in `state_dir/<embedder.name>`. What goes wrong if two embedders of the same dimension share one folder?
2. After `sync`, the lexical index is rebuilt from scratch on open. Why is that cheaper than persisting it, and when would it stop being so?
3. Trace what happens, step by step, when a user edits a section of one file and `sync` runs. Which rows change?
4. *Extend:* add a `characters_by_role(role)` method using a minidb query, not a Python loop over rows.
5. *Measure it:* generate 2,000 character files and time the first sync, a no-change sync, and a sync after one edit. What dominates the first?
6. *Design:* sketch how the app should handle an edit made in the app while the file changed on disk.

Answers: [Appendix C, Chapter 14](appendix-c-answers.md#chapter-14).

---

[🏠 Contents](index.md) · [Next: Chapter 15 — The Desktop App →](15-the-desktop-app.md)
