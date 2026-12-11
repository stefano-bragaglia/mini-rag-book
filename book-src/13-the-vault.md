# Chapter 13 — The Vault

Where does the author's work live? Not in a database file nobody can open, but in **a folder of Markdown files**, in the style of Obsidian: one file per character, readable and editable in any text editor, versionable with Git, and backed up like any other folder. The database is only an *index* over them, and can be thrown away and rebuilt at any time. This chapter defines the file format and the reader that makes this safe.

## 13.1 Decisions

| Question | Answer | Why |
|---|---|---|
| Source of truth | the folder | files outlive any app, and the user can edit them anywhere |
| Vectors in the files? | never | they depend on the model; a new model must not touch the author's text |
| Format | Markdown with a small front matter | readable raw, parsed by a few lines of code |
| Hand edits | tolerated; load what can be read, report the rest | an app that refuses a file because of a typo loses the author's trust |
| Renames | the `id` in the front matter is kept for this purpose; **version 0.1.0 does not use it yet**: a renamed file is indexed as a delete plus an add, which costs only a re-embedding | the app of 0.2.0 will follow moves by `id` |
| Unknown front-matter keys | preserved on save | other tools (Obsidian, scripts) may add their own |
| Images | files beside the Markdown, referenced from the front matter | portraits stay ordinary image files |

A character file:

```markdown
---
id: 3f2a9c...
name: Ada Wren
role: protagonist
images: [ada.png]
---

# Ada Wren

## Goal
Keep the lighthouse burning.

## Motivation
Her younger brother drowned when the light failed.
```

## 13.2 The reader

{{code:src/minirag/vault.py::Character}}

`parse` reads a file and **never fails**: it returns the character it could read together with the list of *problems*, so the interface can say "line 4 of ada.md was ignored" instead of an error dialog.

{{code:src/minirag/vault.py::parse}}

```pycon
>>> from minirag.vault import parse, render
>>> good = parse("---\nid: abc\nname: Ada\nrole: pilot\n---\n\n# Ada\n\n## Goal\nFly home.\n", "ada.md")
>>> good.character.name, good.character.sections, good.problems
>>> broken = parse("---\nname: Marek\nthis line is broken\n\n## Fear\nPrison.\n", "marek.md")
>>> broken.character.name, broken.character.sections, broken.problems
>>> bare = parse("Just some text, no structure at all.", "ines.md")
>>> bare.character.name, bare.character.sections
```

Even the broken file is indexed: its unclosed front matter is read as introduction text, its `Fear` section is kept, and the problem is reported. A file with no front matter gets a name from its file name, and an id is assigned on the next save.

## 13.3 Writing back, carefully

`render` is the inverse: it writes the front matter (keeping unknown keys), the title and the sections. Reading what was written gives back the same character:

```pycon
>>> text = render(good.character)
>>> print(text)
>>> parse(text, "ada.md").character == good.character
```

When the app saves a file it must not silently overwrite a change made on disk after it was read; the plan for the app (Chapter 14) compares the file's content hash with the one it read and asks.

## 13.4 Content hashes

How does the index know that a file changed? By its **content hash** (SHA-256 of its bytes), stored with the character. A modification time is unreliable (copies, Git checkouts, sync tools reset it); a hash is exact, and the cost of hashing a few hundred small files is nothing.

{{code:src/minirag/vault.py::content_hash}}

## Questions and exercises

1. What happens if two files have the same `id` (someone copied a file)? Look at the code in `bible.py` and decide whether that is the right behaviour.
2. Why keep unknown front-matter keys? Give an example from a tool you use.
3. Why is a *content hash* better than a modification time?
4. *Extend:* make `parse` accept a YAML list for `images` written as `- a.png` lines. (Check how the reader already handles it, and what you must change.)
5. *Measure it:* time `scan` + hashing on a folder of 1,000 generated files. When would you switch to checking modification times first?

Answers: [Appendix C, Chapter 13](appendix-c-answers.md#chapter-13).
