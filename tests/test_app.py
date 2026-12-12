"""Test the application model: everything the window does, without a window."""

import tempfile
import unittest
from pathlib import Path

from minirag.appmodel import MODES
from minirag.appmodel import AppModel
from minirag.appmodel import ConflictError
from minirag.appmodel import body_markdown
from minirag.appmodel import describe_answer
from minirag.appmodel import describe_evaluation
from minirag.appmodel import describe_issues
from minirag.appmodel import highlight_ranges
from minirag.appmodel import highlighted_lines
from minirag.appmodel import scale_points
from minirag.bible import CharacterBible
from minirag.consistency import Issue
from minirag.demo import write_demo
from minirag.embedders import HashingEmbedder
from minirag.llm import ScriptedChat
from minirag.rag import Answer
from minirag.rag import Passage


def make_model(*, llm: ScriptedChat | None = None) -> AppModel:
    folder = Path(tempfile.mkdtemp())
    write_demo(folder)
    return AppModel(CharacterBible(folder, HashingEmbedder(), llm=llm))


class HighlightTests(unittest.TestCase):
    def test_finds_text_across_line_breaks(self) -> None:
        self.assertEqual(highlight_ranges("a b\nc d", ["b c"]), ((2, 3),))

    def test_counts_in_utf16_units(self) -> None:
        self.assertEqual(highlight_ranges("😀 x", ["x"]), ((3, 1),))

    def test_ignores_empty_and_missing_snippets(self) -> None:
        self.assertEqual(highlight_ranges("abc", ["", "zzz"]), ())

    def test_special_characters_are_literal(self) -> None:
        self.assertEqual(highlight_ranges("a.b (c)", ["(c)"]), ((4, 3),))


class ScaleTests(unittest.TestCase):
    def test_points_fill_the_area_inside_the_margin(self) -> None:
        self.assertEqual(
            scale_points([(-1.0, 3.0), (1.0, 5.0), (0.0, 4.0)], 200, 100, 20), [(20, 20), (180, 80), (100, 50)]
        )

    def test_degenerate_axes_sit_in_the_middle(self) -> None:
        self.assertEqual(scale_points([(1.0, 1.0), (1.0, 2.0)], 100, 100, 10), [(50, 10), (50, 90)])
        self.assertEqual(scale_points([], 100, 100), [])


class ModelTests(unittest.TestCase):
    def test_listing_is_sorted_by_name(self) -> None:
        names = [name for _, name in make_model().listing()]
        self.assertEqual(names, sorted(names, key=str.lower))
        self.assertEqual(len(names), 8)

    def test_search_returns_distinct_paths_and_highlights_the_open_character(self) -> None:
        model = make_model()
        result = model.search("who takes bribes?", mode="keyword")
        self.assertEqual(result.paths[0], "marek-holt.md")
        view = model.open("marek-holt.md", result.hits)
        self.assertTrue(view.highlights)
        start, length = view.highlights[0]
        self.assertIn("bribe", view.text[start : start + length].lower())
        self.assertFalse(model.open("ada-vale.md", result.hits).highlights)

    def test_open_gives_name_text_and_no_portrait(self) -> None:
        view = make_model().open("ada-vale.md")
        self.assertEqual(view.name, "Ada Vale")
        self.assertIn("## Goal", view.text)
        self.assertIsNone(view.portrait)

    def test_save_writes_reindexes_and_reports_problems(self) -> None:
        model = make_model()
        view = model.open("ada-vale.md")
        problems = model.save("ada-vale.md", view.text + "\n## Secret\nShe keeps a parrot named Biscuit.\n")
        self.assertEqual(problems, ())
        self.assertEqual(model.search("parrot", mode="keyword").paths[0], "ada-vale.md")
        self.assertTrue(model.save("ada-vale.md", "---\nname: Ada\nbroken line\n---\n## Goal\nx\n"))

    def test_save_refuses_to_overwrite_a_change_made_on_disk(self) -> None:
        model = make_model()
        view = model.open("ada-vale.md")
        (model.bible.folder / "ada-vale.md").write_text("changed elsewhere", encoding="utf-8")
        with self.assertRaises(ConflictError):
            model.save("ada-vale.md", view.text + "mine")
        model.save("ada-vale.md", view.text + "mine", overwrite=True)
        self.assertTrue((model.bible.folder / "ada-vale.md").read_text().endswith("mine"))

    def test_save_does_not_leave_temporary_files(self) -> None:
        model = make_model()
        model.save("ada-vale.md", model.open("ada-vale.md").text)
        self.assertEqual(list(model.bible.folder.glob("*.tmp")), [])

    def test_create_makes_a_new_file_with_a_free_name(self) -> None:
        model = make_model()
        first = model.create("Dr. Eve Stone", "mentor")
        second = model.create("Dr. Eve Stone")
        self.assertEqual((first, second), ("dr-eve-stone.md", "dr-eve-stone-2.md"))
        self.assertEqual(len(model.listing()), 10)
        self.assertEqual(model.create("!!!"), "character.md")

    def test_similar_and_map(self) -> None:
        model = make_model()
        self.assertEqual(len(model.similar("ada-vale.md", 3)), 3)
        self.assertEqual({p.path for p in model.cast_map()}, {path for path, _ in model.listing()})

    def test_sync_picks_up_outside_edits(self) -> None:
        model = make_model()
        (model.bible.folder / "ines-calloway.md").unlink()
        self.assertEqual(model.sync().removed, ["ines-calloway.md"])

    def test_evaluate_needs_a_benchmark(self) -> None:
        model = make_model()
        reports = model.evaluate()
        self.assertEqual(tuple(reports), MODES)
        table = describe_evaluation(reports).splitlines()
        self.assertEqual(table[0], "| Metric | keyword | semantic | hybrid |")
        self.assertTrue(any(line.startswith("| recall@5 |") for line in table))
        self.assertTrue(all("**" in line for line in table if line.startswith("| mrr |")))
        (model.bible.folder / "benchmark.jsonl").unlink()
        with self.assertRaises(FileNotFoundError):
            model.evaluate()

    def test_check_and_ask_need_a_language_model(self) -> None:
        model = make_model()
        self.assertFalse(model.has_llm)
        with self.assertRaises(RuntimeError):
            model.check()
        with self.assertRaises(RuntimeError):
            model.ask("who?")

    def test_check_and_ask_with_a_model(self) -> None:
        model = make_model(llm=ScriptedChat(lambda _: '{"issues": []}'))
        self.assertTrue(model.has_llm)
        self.assertEqual(model.check(), [])
        answering = make_model(llm=ScriptedChat(["Marek takes bribes [1]."]))
        answer = answering.ask("who takes bribes?")
        self.assertEqual(answer.cited, (1,))


class DescribeTests(unittest.TestCase):
    def test_issues(self) -> None:
        issue = Issue(("a.md", "b.md"), "A lives alone, B visits A.", ("lives alone", "visits"))
        text = describe_issues([issue], {"a.md": "Ada", "b.md": "Bram"})
        self.assertIn("Ada and Bram: A lives alone", text)
        self.assertIn('"visits"', text)
        self.assertEqual(describe_issues([], {}), "No contradictions found.")

    def test_body_markdown_and_highlighted_lines(self) -> None:
        self.assertEqual(body_markdown("---\r\nname: A\r\n---\r\n\r\n## Goal\r\nx"), "## Goal\r\nx")
        self.assertEqual(body_markdown("---\nname: A\n---"), "")
        self.assertEqual(highlighted_lines("one\ntwo three", [(0, 7)]), ["one", "two"])

    def test_answer_as_markdown(self) -> None:
        shown = (Passage("1", "A · Goal", "x"), Passage("2", "Noor · Motivation", "y", 0.5))
        text = describe_answer(Answer("A [1].", shown, (1,), ()), markdown=True)
        self.assertEqual(
            text.splitlines()[2:],
            [
                "**Sources**",
                "",
                "- [1] A · Goal",
                "",
                "**Retrieved, not cited**",
                "",
                "- [2] Noor · Motivation (0.500)",
            ],
        )

    def test_answer(self) -> None:
        passages = (Passage("1", "Marek · Goal", "x"),)
        text = describe_answer(Answer("Yes [1] [4].", passages, (1,), (4,)))
        self.assertIn("[1] Marek · Goal", text)
        self.assertIn("[4]", text.splitlines()[-1])
        shown = (Passage("1", "A · Goal", "x"), Passage("2", "Noor · Motivation", "y", 0.6123))
        self.assertIn(
            "Retrieved, not cited:\n[2] Noor · Motivation (0.612)", describe_answer(Answer("A [1].", shown, (1,), ()))
        )
        self.assertEqual(describe_answer(Answer("I don't know.", (), (), ())), "I don't know.")
