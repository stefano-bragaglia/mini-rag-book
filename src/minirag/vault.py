"""Read and write character files: Markdown with a small front matter, tolerant of hand edits."""

import hashlib
import re
import uuid
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

SECTIONS = ("Goal", "Motivation", "Conflict", "Epiphany", "Arc", "Notes")
"""The Snowflake-method headings the app offers for a new character."""

_KEY_VALUE = re.compile(r"^([A-Za-z_][\w-]*)\s*:\s*(.*)$")
_HEADING = re.compile(r"^(#{1,2})\s+(.*?)\s*$")


@dataclass
class Character:
    """Hold one character bible entry.

    :param path: the file's path relative to the vault, with ``/`` separators.
    :param id: a stable identifier that survives renames; stored in the front matter.
    :param name: the character's name.
    :param role: the character's role in the story, such as ``protagonist``; may be empty.
    :param images: image paths relative to the file's folder.
    :param sections: heading to text, in file order; the headings are free, the Snowflake ones are in :data:`SECTIONS`.
    :param extra: front matter keys the app does not know, kept as written so that saving never drops them.
    """

    path: str
    id: str
    name: str
    role: str = ""
    images: list[str] = field(default_factory=list)
    sections: dict[str, str] = field(default_factory=dict)
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def text(self) -> str:
        """Return everything the character says about itself, as plain text.

        :return: the sections joined under their headings.
        """
        return "\n\n".join(f"{heading}: {body}" for heading, body in self.sections.items() if body)


@dataclass(frozen=True)
class Parsed:
    """Hold the result of reading a file.

    :param character: what could be read; always present, even from a broken file.
    :param problems: things the reader had to ignore or guess, for the user to look at.
    """

    character: Character
    problems: tuple[str, ...] = ()


def content_hash(data: bytes) -> str:
    """Return a short fingerprint of a file's bytes, to tell whether it changed.

    :param data: the file's content.
    :return: a hexadecimal digest.
    """
    return hashlib.sha256(data).hexdigest()[:16]


def parse(text: str, path: str) -> Parsed:
    r"""Read a character file, leniently.

    Anything unreadable is reported in ``problems`` and skipped; the rest is kept.
    A file without front matter, without a name, or with odd lines is still a character.

    >>> p = parse("---\\nname: Ada\\nrole: pilot\\n---\\n## Goal\\nFly.\\n", "ada.md")
    >>> (p.character.name, p.character.role, p.character.sections)
    ('Ada', 'pilot', {'Goal': 'Fly.'})

    :param text: the file's content.
    :param path: its path relative to the vault.
    :return: the character and the problems found.
    """
    problems: list[str] = []
    front, body = _split_front_matter(text, problems)
    fields = _read_front_matter(front, problems)
    heading, sections = _read_body(body)
    name = fields.pop("name", "") or heading or Path(path).stem.replace("-", " ").replace("_", " ").title()
    identifier = fields.pop("id", "") or f"path:{path}"
    role = fields.pop("role", "")
    images = _read_list(fields.pop("images", ""))
    return Parsed(Character(path, identifier, name, role, images, sections, fields), tuple(problems))


def render(character: Character) -> str:
    """Write a character as a Markdown file.

    Reading the result back with :func:`parse` gives the same character.

    :param character: the character.
    :return: the file's content.
    """
    lines = ["---", f"id: {character.id}", f"name: {character.name}"]
    if character.role:
        lines.append(f"role: {character.role}")
    if character.images:
        lines.append(f"images: [{', '.join(character.images)}]")
    lines += [f"{key}: {value}" for key, value in character.extra.items()]
    lines += ["---", "", f"# {character.name}", ""]
    for heading, body in character.sections.items():
        lines += [f"## {heading}", body, ""]
    return "\n".join(lines).rstrip("\n") + "\n"


def new_character(path: str, name: str, role: str = "") -> Character:
    """Make an empty character with a fresh identifier and the Snowflake sections.

    :param path: the file's path relative to the vault.
    :param name: the character's name.
    :param role: the character's role; empty by default.
    :return: the character.
    """
    return Character(path, uuid.uuid4().hex, name, role, sections=dict.fromkeys(SECTIONS, ""))


def scan(folder: Path) -> dict[str, Path]:
    """List the Markdown files of a vault, skipping hidden folders.

    :param folder: the vault's root.
    :return: relative path (with ``/``) to absolute path, sorted.
    """
    found = {
        p.relative_to(folder).as_posix(): p
        for p in folder.rglob("*.md")
        if not any(part.startswith(".") for part in p.relative_to(folder).parts)
    }
    return dict(sorted(found.items()))


def _read_body(body: str) -> tuple[str, dict[str, str]]:
    """Return the ``#`` title and the ``##`` sections; text before the first section is called ``Introduction``."""
    title = ""
    sections: dict[str, list[str]] = {}
    current = "Introduction"
    for line in body.splitlines():
        match = _HEADING.match(line)
        if match and len(match.group(1)) == 1:
            title = title or match.group(2)
        elif match:
            current = match.group(2)
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)
    return title, {
        h: "\n".join(lines).strip() for h, lines in sections.items() if h != "Introduction" or "".join(lines).strip()
    }


def _read_front_matter(front: str, problems: list[str]) -> dict[str, str]:
    fields: dict[str, str] = {}
    last = ""
    for number, line in enumerate(front.splitlines(), start=1):
        match = _KEY_VALUE.match(line)
        if not line.strip():
            continue
        if match:
            last = (
                match.group(1).lower() if match.group(1).lower() in {"id", "name", "role", "images"} else match.group(1)
            )
            fields[last] = match.group(2).strip()
        elif line.lstrip().startswith("- ") and last:
            fields[last] = (fields[last] + ", " if fields[last] else "") + line.lstrip()[2:].strip()
        else:
            problems.append(f"front matter line {number} ignored: {line.strip()!r}")
    return fields


def _read_list(value: str) -> list[str]:
    return [item.strip().strip("\"'") for item in value.strip("[]").split(",") if item.strip()]


def _split_front_matter(text: str, problems: list[str]) -> tuple[str, str]:
    text = text.lstrip("﻿")
    if not text.startswith("---"):
        return "", text
    lines = text.splitlines()
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            return "\n".join(lines[1:i]), "\n".join(lines[i + 1 :])
    problems.append("front matter is not closed with '---'; the whole file is read as text")
    return "", "\n".join(lines[1:])


def iter_images(character: Character, folder: Path) -> Iterator[Path]:
    """Yield the character's image files that exist.

    :param character: the character.
    :param folder: the vault's root.
    :return: an iterator over absolute paths.
    """
    base = (folder / character.path).parent
    for image in character.images:
        candidate = base / image
        if candidate.is_file():
            yield candidate
